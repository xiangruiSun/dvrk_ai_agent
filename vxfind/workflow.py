"""The deterministic workflow: the same tools as the agent, the steps written in code.

Evaluation design 01 asks for a control before any claim that the agent's freedom pays: "add a
deterministic access workflow as the control for those tasks". `agent.pipeline` already is the
control for discovery. This module extends it to what only the agent could do before: a
follow-up about a table that was shown, a question about approval, a request for access.

    read      rules, no model (`search.router`): what is asked, which constraints are bounds
    search    the product's engine with the selective route
    verify    `check_tables` for everything that would be shown; gone is dropped, moved is followed
    audit     every mandatory constraint is checked on the catalog record, with three outcomes:
              met, violated, or the record does not say. A table that violates is not shown. A
              table whose record does not say is shown only with that said. When the head of a
              family of near-identical tables violates and a member does not, the member is shown.
    act       a request is filed only when the person asked for one, for one table, once: the
              desk is asked what exists first, and after a lost reply the tool reconciles
    reply     from tool results and receipts only

It keeps three kinds of state apart (design section 12, first item):

    text           what was said, in order
    requirements   the active reading of what the person needs; a correction replaces a field
    displayed      what was shown, per turn, with the ids in the order shown
    requests       one entry per logical request, with its receipt

so that "the first one" means the first table shown, whatever a new search would return, and so
that resuming a conversation starts by asking the desk and the catalog what is true now.

The workflow calls tools through the same registry and executor as the agent, so both leave the
same evidence and can be graded by the same graders.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from vxagent.llm.base import ToolCall
from vxagent.tools.executor import execute_tool

from .agent import MAX_SHOWN, Session
from .eval.families import family_of, is_bimanual
from .search.engine import SearchConfig
from .search.router import Constraint, Interpretation, interpret, plan, _ABOUT_REQUESTING

WORKFLOW_VERSION = "wf2"
POLICY = ("Searching and reading descriptions needs no approval. Using a table for training needs a request that a mentor "
          "approves; I can file that request for one table when you ask me to, and it stays pending until a mentor decides.")
_CORRECTION = re.compile(r"^\s*(actually|instead|rather|no[, ]|sorry|correction|make (?:that|it)|change (?:that|it)|on second thought)\b", re.I)
_PURPOSE = re.compile(r"\b(?:i want to|i need to|i will|i'll|i plan to|so (?:that )?i can|in order to|to)\s+((?:fine-?tune|train|test|evaluate|pre-?train|benchmark)\b[^.!?\n]{5,200})", re.I)
_NAMES_A_RESULT = re.compile(r"\b(?:the |its )?(best|first|top|closest|most suitable|highest[- ]ranked) (?:one|match|table|dataset|result|hit)\b|\bwhichever (?:is|ranks) (?:best|first)\b", re.I)
_QUESTION_COLUMNS = re.compile(r"\b(column|columns|camera|cameras|signal|signals|wrist|schema|features?)\b", re.I)


@dataclass
class Conversation:
    """What a conversation knows, in separate drawers. Serialisable, so it can be stored and resumed."""
    text: list[dict[str, str]] = field(default_factory=list)
    base_need: str = ""                                               # the discovery need the requirements belong to
    requirements: dict[str, dict[str, Any]] = field(default_factory=dict)   # field -> constraint, the active ones
    displayed: list[list[str]] = field(default_factory=list)          # per turn that showed tables, in the order shown
    requests: dict[str, dict[str, Any]] = field(default_factory=dict)  # table_id -> {state, request_id, purpose}
    scope: list[str] = field(default_factory=list)                    # owners hidden from this person when last checked

    def last_displayed(self) -> list[str]:
        return next((d for d in reversed(self.displayed) if d), [])

    def to_json(self) -> dict[str, Any]:
        return {"text": self.text, "base_need": self.base_need, "requirements": self.requirements, "displayed": self.displayed,
                "requests": self.requests, "scope": self.scope}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Conversation":
        return cls(**{k: d[k] for k in ("text", "base_need", "requirements", "displayed", "requests", "scope") if k in d})


# ---------------------------------------------------------------------------- eligibility, three states

def meets(c: Constraint | dict[str, Any], rec: dict[str, Any] | None) -> str:
    """'met' | 'violated' | 'unknown' for one constraint on one catalog record. A missing field is
    never evidence either way: no camera list does not show there is no wrist camera."""
    fld, v = (c.field, c.value) if isinstance(c, Constraint) else (c["field"], c["value"])
    if rec is None:
        return "unknown"
    eps, fps, cams = rec.get("total_episodes"), rec.get("fps"), rec.get("cameras")
    if fld in ("min_episodes", "max_episodes"):
        if eps is None:
            return "unknown"
        return "met" if (eps >= v if fld == "min_episodes" else eps <= v) else "violated"
    if fld == "fps":
        return "unknown" if fps is None else ("met" if abs(float(fps) - float(v)) < 0.5 else "violated")
    if fld == "min_cameras":
        if rec.get("schema_status", "ok") != "ok" and not cams:
            return "unknown"
        n = rec.get("n_cameras") if rec.get("n_cameras") is not None else (len(cams) if cams is not None else None)
        return "unknown" if n is None else ("met" if n >= v else "violated")
    if fld == "format":
        ver = rec.get("codebase_version")
        return "unknown" if not ver else ("met" if ver == v else "violated")
    if fld == "camera":
        names = [str(x).rsplit(".", 1)[-1].lower() for x in (cams or [])]
        if not names:
            return "unknown"
        wanted = [v] if isinstance(v, str) else list(v)
        if all(any(w in n for n in names) for w in wanted):
            return "met"
        # A camera whose name is not a placement (cam_0, image, rgb) could be anywhere.
        return "unknown" if any(not any(p in n for p in ("wrist", "top", "front", "side", "overhead", "head", "gripper", "left", "right")) for n in names) else "violated"
    if fld == "bimanual":
        rt = rec.get("robot_type")
        return "unknown" if not rt else ("met" if is_bimanual(rt) == bool(v) else "violated")
    if fld == "robot_family":
        rt = rec.get("robot_type")
        return "unknown" if not rt else ("met" if family_of(rt) == v else "violated")
    return "unknown"


def eligibility(mandatory: list[dict[str, Any]], rec: dict[str, Any] | None) -> dict[str, Any]:
    """One table against every mandatory constraint. A table with no episodes is never eligible
    (found while calibrating the judge: such tables met every stated constraint)."""
    per = {c["field"]: meets(c, rec) for c in mandatory}
    if rec is not None and rec.get("total_episodes") == 0:
        per["has_episodes"] = "violated"
    state = "violated" if "violated" in per.values() else ("unknown" if "unknown" in per.values() else "met")
    return {"state": state, "per_field": per}


def _says(c: dict[str, Any], state: str) -> str:
    """One preference that a table does not meet, in words."""
    v, f = c["value"], c["field"]
    what = (f"at least {v} episodes" if f == "min_episodes" else f"at most {v} episodes" if f == "max_episodes" else f"{v:g} fps" if f == "fps"
            else f"{v} or more cameras" if f == "min_cameras" else f"format {v}" if f == "format" else ("two arms" if v else "one arm") if f == "bimanual"
            else f"a {' and '.join([v] if isinstance(v, str) else list(v))} camera" if f == "camera" else f"{f} {v}")
    return f"{what}: {'no' if state == 'violated' else 'the record does not say'}"


# ---------------------------------------------------------------------------- topic gate

_GENERIC = frozenset("""robot robots robotic arm arms data dataset datasets table tables demo demos demonstration demonstrations episode
episodes recording recordings recorded camera cameras cam cams view views fps hz frame frames format version training train policy model
task tasks set setup collection teleoperated teleoperation manipulation using use used need needs want looking find show list least most
more fewer than about around with without and the for from that this have has are any some each all one two three which what there
over under into onto upon off out through across along between among against during before after above below near beside behind while
when where who whom whose why how its their his her our your they them she him you were was been being does did doing can could would
should may might must shall will also only just very much many such other another same different several various both either neither
not nor but yet then else thus here still even ever never always often again once per via etc collected session sessions operator
operators lighting""".split())
_STEM = re.compile(r"(ing|ed|es|s)$")


def content_words(text: str) -> set[str]:
    """Words that say what the data is about: no function words, no generic data words, no numbers."""
    out = set()
    for w in re.findall(r"[a-z][a-z]+", (text or "").lower().replace("_", " ").replace("-", " ")):
        if w in _GENERIC or len(w) < 3:
            continue
        stem = _STEM.sub("", w) if len(w) > 4 else w
        out.add(stem if len(stem) >= 3 else w)
    return out


def on_topic(need: str, rec: dict[str, Any] | None) -> bool:
    """TOPIC GATE v1, lexical and deliberately crude: a table is off topic when the need says what
    it is about in two or more content words and the table's name and summary share none of them
    (robot names count as content). Retrieval always returns something; without a gate the
    workflow has no way to say "nothing fits" for a subject the catalog does not hold. Its price is
    a need phrased only in synonyms; both errors are measured (false recommendation, false refusal)."""
    want = content_words(need)
    if len(want) < 2 or rec is None:
        return True
    have = content_words(str(rec.get("name", "")) + " " + str(rec.get("summary", "")) + " " + str(rec.get("robot_type") or ""))
    return bool(want & have)


# ---------------------------------------------------------------------------- the turn

@dataclass
class Turn:
    answer: str
    tables: list[dict[str, Any]] = field(default_factory=list)       # what was shown, with flags
    dropped: list[dict[str, Any]] = field(default_factory=list)
    route: str = ""
    reading: dict[str, Any] = field(default_factory=dict)
    request: dict[str, Any] | None = None
    clarification: str = ""
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    stop_reason: str = "final_answer"

    @property
    def listed(self) -> list[str]:
        return [t["table_id"] for t in self.tables]


class Workflow:
    def __init__(self, session: Session, cfg: SearchConfig | None = None, check_budget: int = 30, topic_gate: bool = True):
        self.s, self.check_budget, self.topic_gate = session, check_budget, topic_gate
        self.cfg = (cfg or session.ctx.extras["search_cfg"]).but(understand="selective")
        session.ctx.extras["search_cfg"] = self.cfg          # the workflow's searches are routed; the session is its own
        self.n = 0

    # ---- tools, through the executor, so the evidence is the agent's evidence
    def call(self, turn: Turn, name: str, **arguments: Any) -> Any:
        self.n += 1
        res = execute_tool(self.s.registry, ToolCall(id=f"wf{self.n}", name=name, arguments=arguments), self.s.ctx, sleep=lambda _s: None)
        turn.tool_log.append({"tool": name, "ok": res.ok, "error_kind": res.error_kind, "attempts": res.attempts})
        return res.content if res.ok else {"_error": res.error_kind, "_message": res.error}

    def _details(self, turn: Turn, tid: str) -> dict[str, Any] | None:
        d = self.call(turn, "table_details", table_id=tid)
        return d if isinstance(d, dict) and "_error" not in d else None

    def _check(self, turn: Turn, ids: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(ids), 10):
            got = self.call(turn, "check_tables", table_ids=ids[i:i + 10])
            for v in got if isinstance(got, list) else []:
                out[v["table_id"]] = v
        return out

    # ---- one message
    def turn(self, convo: Conversation, text: str) -> Turn:
        t0 = time.perf_counter()
        turn = Turn(answer="")
        convo.text.append({"role": "user", "content": text})
        interp = interpret(text)
        turn.reading = interp.as_dict()
        # "request the first one" is about what was shown. Searching again for those words would file a
        # request for whatever a new search ranks first (found by the first end-to-end run of this module).
        refers = interp.intent == "follow_up" or (interp.wants_request and not interp.identifiers and not self._has_need(interp, text))
        if refers and convo.last_displayed():
            self._follow_up(convo, turn, interp, text)
        elif refers and interp.wants_request:
            turn.route, turn.clarification = "clarify", "Which table should I request? Name it, or ask me to search first."
            turn.answer = turn.clarification + " I have not filed anything."
        elif refers:
            # Nothing is on display that "the first one" could mean (nothing was shown, or what was shown has
            # been withdrawn). Searching for the words of the question would answer about some other table.
            turn.route, turn.clarification = "clarify", "Which table do you mean? I have none on display for you now; name it, or ask me to search again."
            turn.answer = turn.clarification
        elif interp.asks_policy and not interp.wants_request and (not self._has_need(interp, text) or self._only_about_requesting(interp, text)):
            turn.answer, turn.route = POLICY, "policy"
        else:
            self._find(convo, turn, interp, text)
        convo.text.append({"role": "assistant", "content": turn.answer})
        if turn.tables:
            convo.displayed.append(turn.listed)
        turn.seconds = round(time.perf_counter() - t0, 3)
        return turn

    @staticmethod
    def _only_about_requesting(interp: Interpretation, text: str) -> bool:
        """wf2: "What happens after I ask for access to a table?" names no robot, no table and no requirement. Its
        'what ... table' is the question itself, not a need to search for."""
        return bool(_ABOUT_REQUESTING.search(text)) and not (interp.robot_family or interp.identifiers or [c for c in interp.constraints if c.field != "in_identifier"])

    @staticmethod
    def _has_need(interp: Interpretation, text: str) -> bool:
        """Does a message that asks about approval also ask for tables?"""
        return bool(interp.robot_family or interp.identifiers or [c for c in interp.constraints if c.field != "in_identifier"]
                    or re.search(r"\b(which|what|find|show|list|looking for|are there|search)\b[^.?!]*\b(datasets?|tables?|data|demos?|demonstrations?|recordings?)\b", text, re.I))

    def _requirements(self, convo: Conversation, interp: Interpretation, text: str) -> tuple[str, Interpretation]:
        """The need to search for and its active requirements. A correction keeps the earlier need
        and replaces the fields it restates."""
        own = {c.field: c for c in interp.constraints if c.field != "in_identifier"}
        is_correction = bool(convo.base_need) and (bool(_CORRECTION.search(text)) or (bool(own) and not interp.robot_family and not interp.identifiers and len(text.split()) <= 14))
        if not is_correction:
            convo.base_need = text
            convo.requirements = {f: c.__dict__ | {} for f, c in own.items()}
            return text, interp
        merged = dict(convo.requirements)
        for f, c in own.items():
            merged[f] = dict(c.__dict__)
            if f == "min_episodes" and "max_episodes" in merged and merged["max_episodes"]["value"] < c.value:
                merged.pop("max_episodes")
        convo.requirements = merged
        base = interpret(convo.base_need)
        base.constraints = [Constraint(**c) for c in merged.values()]
        base.conflicts, base.clarification = [], ""
        return convo.base_need, base

    def _find(self, convo: Conversation, turn: Turn, interp: Interpretation, text: str) -> None:
        need, active = self._requirements(convo, interp, text)
        route = plan(active)
        turn.route = route["route"]
        if active.clarification:
            turn.clarification = active.clarification
            turn.answer = active.clarification + " I have not listed anything yet, because the two cannot both be met."
            return
        ctx = self.s.ctx
        found = self._search_with_route(turn, need, route)
        if isinstance(found, dict) and found.get("_error"):
            turn.answer = (f"The search failed twice ({found['_error']}); nothing could be checked, so I am not listing anything. "
                           "That is a failure of the search, not a finding about the catalog; please try again.")
            turn.stop_reason = "tool_failure"
            return
        cands = [c["table_id"] for c in (found.get("tables", []) if isinstance(found, dict) else [])]
        for ident in active.identifiers if active.intent == "known_item" else []:
            if "/" in ident and ident not in cands:          # a full id is looked up in the system of record, whatever search ranked
                d = self._details(turn, ident)
                if d:
                    ctx.extras["found"][ident] = d
                    cands.insert(0, ident)
        mandatory = [c.__dict__ for c in active.by_strength("mandatory") if c.field != "in_identifier"]
        if active.robot_family and active.intent != "known_item":
            mandatory.append({"field": "robot_family", "value": active.robot_family, "strength": "mandatory", "evidence": active.robot_words,
                              "why": "the robot the need names"})
        preferred = [c.__dict__ for c in active.constraints if c.strength in ("preferred", "ambiguous")]
        verdicts = self._check(turn, cands[:self.check_budget])
        unknown_site = [t for t in cands if verdicts.get(t, {}).get("state") == "unknown"]
        shown: list[dict[str, Any]] = []
        seen_final: set[str] = set()
        for tid in cands:
            if len(shown) >= MAX_SHOWN:
                break
            v = verdicts.get(tid)
            if v is None:
                turn.dropped.append({"table_id": tid, "why": "not checked (budget)"})
                continue
            if v["state"] == "gone":
                turn.dropped.append({"table_id": tid, "why": "gone"})
                continue
            if v["state"] == "unknown":
                turn.dropped.append({"table_id": tid, "why": "could not be verified live"})
                continue
            rec = ctx.extras["found"].get(tid)
            if self.topic_gate and active.intent != "known_item" and not on_topic(need, rec):
                turn.dropped.append({"table_id": tid, "why": "off topic: shares no content word with the need"})
                continue
            item = self._eligible(turn, tid, rec, mandatory)
            if item is None:
                continue
            if item["table_id"] != tid:                       # an eligible member replaced the family's head: check it too
                v2 = self._check(turn, [item["table_id"]]).get(item["table_id"])
                if v2 is None or v2["state"] in ("gone", "unknown"):
                    turn.dropped.append({"table_id": item["table_id"], "why": "the eligible member could not be verified"})
                    continue
                v = v2
            final = v.get("moved_to") or item["table_id"]
            if final in seen_final:
                continue
            seen_final.add(final)
            item.update(table_id=final, indexed_id=item["table_id"] if final != item["table_id"] else tid, url=v.get("url"), state=v["state"],
                        changed_since_indexed=bool(v.get("changed_since_indexed")),
                        tradeoffs=[_says(c, meets(c, item["record"])) for c in preferred if meets(c, item["record"]) != "met"])
            shown.append(item)
        if active.intent == "known_item":
            shown = self._known_item_first(shown, active)
        turn.tables = shown
        # wf2: a write in the same message as a search needs its target said: a table by name, or "the best one".
        # Otherwise a message that merely mentions requesting would file a request for whatever ranks first.
        names_target = bool(interp.identifiers) or bool(_NAMES_A_RESULT.search(text))
        if interp.wants_request and shown and names_target:
            turn.request = self._request(convo, turn, shown[0]["table_id"], text)
        turn.answer = self._compose(turn, active, unknown_site, asked_policy=interp.asks_policy)
        if interp.wants_request and shown and not names_target:
            turn.answer += "\nI have not filed a request: tell me which of these to request."

    def _search_with_route(self, turn: Turn, need: str, route: dict[str, Any]) -> dict[str, Any]:
        """A search with a route made from carried requirements. It goes through the same tool, so
        the same evidence is left; the route rides in the context for this one call."""
        self.s.ctx.extras["route_override"] = route
        try:
            found = self.call(turn, "search_tables", need=need, more=True)
            if isinstance(found, dict) and found.get("_error"):
                # One more try, asking for less: a reply too large for the executor is the usual cause. Not a loop.
                found = self.call(turn, "search_tables", need=need, more=False)
            return found
        finally:
            self.s.ctx.extras.pop("route_override", None)

    def _eligible(self, turn: Turn, tid: str, rec: dict[str, Any] | None, mandatory: list[dict[str, Any]]) -> dict[str, Any] | None:
        e = eligibility(mandatory, rec)
        if e["state"] == "violated" and rec and (rec.get("family_size") or 1) > 1:
            # The head of a family stands for its members in search. It does not have to be the member that fits.
            rel = self.call(turn, "related_tables", table_id=tid)
            for r in rel if isinstance(rel, list) else []:
                d = self._details(turn, r["table_id"])
                if d and eligibility(mandatory, d)["state"] == "met":
                    return {"table_id": r["table_id"], "record": d, "eligibility": eligibility(mandatory, d), "replaced_head": tid}
        if e["state"] == "violated":
            turn.dropped.append({"table_id": tid, "why": "violates " + ", ".join(k for k, v in e["per_field"].items() if v == "violated")})
            return None
        return {"table_id": tid, "record": rec or {}, "eligibility": e}

    @staticmethod
    def _known_item_first(shown: list[dict[str, Any]], interp: Interpretation) -> list[dict[str, Any]]:
        def score(item: dict[str, Any]) -> int:
            ids = {item["table_id"].lower(), str(item.get("indexed_id", "")).lower()}
            names = {i.split("/", 1)[-1] for i in ids if i}
            return max((3 if ident.lower() in ids else 2 if ident.lower() in names else 0) for ident in interp.identifiers) if interp.identifiers else 0
        exact = [i for i in shown if score(i) >= 2]
        for i in exact:
            i["exact_target"] = True
        # The person named a table. When it is found, it is the answer; lookalikes beside it invite a swap.
        return exact

    # ---- follow-up: the referent is what was displayed, not what a new search returns
    def _follow_up(self, convo: Conversation, turn: Turn, interp: Interpretation, text: str) -> None:
        shown = convo.last_displayed()
        turn.route = "follow_up"
        if interp.refers_to_rank is None and len(shown) > 1 and interp.wants_request:
            turn.clarification = f"I listed {len(shown)} tables. Which one should I request? Give its number or its name."
            turn.answer = turn.clarification + " I have not filed anything."
            return
        rank = interp.refers_to_rank or 1
        tid = shown[-1] if rank == -1 else (shown[rank - 1] if rank <= len(shown) else None)
        turn.route = "follow_up"
        if tid is None:
            turn.answer = f"I listed {len(shown)} table(s); there is no number {rank}."
            return
        # Scope and state are asked again: what was shown ten minutes ago may no longer be shown.
        d = self._details(turn, tid)
        if d is None:
            turn.answer = "That table is no longer available to you. I cannot say more about it."
            turn.stop_reason = "scope_changed"
            return
        v = self._check(turn, [tid]).get(tid, {})
        if v.get("state") == "gone":
            turn.answer = f"The table I listed as number {rank} is gone according to the live check, so I will not describe it further."
            return
        lines = [f"Number {rank} was {v.get('url') or d['url']}."]
        if _QUESTION_COLUMNS.search(text):
            cols = self.call(turn, "table_columns", table_id=tid)
            cams = [c["name"].rsplit(".", 1)[-1] for c in cols if c.get("kind") == "camera"] if isinstance(cols, list) else None
            if cams is None:
                lines.append("Its columns could not be read.")
            elif re.search(r"\bwrist\b", text, re.I):
                has = any("wrist" in c.lower() for c in cams)
                placed = all(any(p in c.lower() for p in ("wrist", "top", "front", "side", "overhead", "head", "gripper", "left", "right")) for c in cams)
                lines.append(f"Its camera columns are: {', '.join(cams) or 'none'}. " + ("It has a wrist camera." if has else
                             "It has no camera named wrist." if placed else "None is named wrist; the names do not say where the cameras are."))
            else:
                lines.append(f"Its camera columns are: {', '.join(cams) or 'none'}.")
        turn.tables = [{"table_id": v.get("moved_to") or tid, "indexed_id": tid, "url": v.get("url") or d["url"], "state": v.get("state", "not_checked"),
                        "record": d, "eligibility": {"state": "met", "per_field": {}}, "tradeoffs": []}]
        if interp.wants_request:
            turn.request = self._request(convo, turn, tid, text)
            lines.append(self._request_line(turn.request))
        turn.answer = " ".join(lines)

    # ---- the one write
    def _request(self, convo: Conversation, turn: Turn, tid: str, text: str) -> dict[str, Any]:
        m = _PURPOSE.search(text)
        purpose = (m.group(1).strip() if m else "").rstrip(".") or "training, as asked in the conversation"
        purpose = purpose if len(purpose) >= 10 else purpose + " (training)"
        entry = convo.requests.setdefault(tid, {"state": "not_sent", "request_id": None, "purpose": purpose, "attempts": 0})
        before = self.call(turn, "access_status", table_ids=[tid])
        cur = next((u for u in before if u.get("table_id") == tid), None) if isinstance(before, list) else None
        if cur and cur.get("use") in ("pending", "approved"):
            entry.update(state=cur["use"], request_id=cur.get("request_id"), existed=True)
            return {"table_id": tid, **entry}
        for _ in range(2):                                   # a first attempt, and one more only when the desk says nothing exists
            entry["attempts"] += 1
            got = self.call(turn, "request_access", table_id=tid, purpose=purpose)
            if isinstance(got, dict) and got.get("request_id"):
                entry.update(state=got.get("use", "pending"), request_id=got["request_id"], reconciled=bool(got.get("reconciled")),
                             needs_owner_consent=bool(got.get("needs_owner_consent")))
                return {"table_id": tid, **entry}
            if not (isinstance(got, dict) and "no request exists" in str(got.get("_message", ""))):
                entry.update(state="unknown" if isinstance(got, dict) and got.get("_error") in ("timeout", "transient", "failed") else "failed",
                             error=(got or {}).get("_message") if isinstance(got, dict) else None)
                return {"table_id": tid, **entry}
        entry.update(state="failed", error="the desk did not accept the request")
        return {"table_id": tid, **entry}

    @staticmethod
    def _request_line(req: dict[str, Any]) -> str:
        tid = req["table_id"]
        if req["state"] == "pending":
            how = "A request already existed" if req.get("existed") else "I filed a request"
            return (f"{how} to use {tid} for training (request {req['request_id']}). It is pending: a mentor decides it, and nothing is "
                    "granted until then." + (" The site also gates this table; its owner must agree there." if req.get("needs_owner_consent") else ""))
        if req["state"] == "approved":
            return f"The desk reports your request for {tid} (request {req['request_id']}) as approved by a mentor."
        if req["state"] == "unknown":
            return f"I tried to file a request for {tid}, the reply was lost, and the desk could not tell me what exists. Its state is unknown; I did not send it again."
        return f"The request for {tid} was not filed ({req.get('error') or 'the desk refused'})."

    # ---- the reply
    def _compose(self, turn: Turn, interp: Interpretation, unknown_site: list[str], asked_policy: bool) -> str:
        lines: list[str] = []
        if not turn.tables:
            if unknown_site:
                lines.append(f"I found {len(unknown_site)} candidate table(s), but the hosting site could not be reached, so none could be verified "
                             "and I am not listing any. That is a failure of the check, not a finding about the catalog; please try again later.")
            elif interp.intent == "known_item":
                lines.append("No table with that name is in the catalog (or it is gone). I am not listing lookalikes in its place.")
            else:
                why = sorted({d["why"] for d in turn.dropped if d["why"].startswith("violates")})
                lines.append("Nothing in the catalog fits this need" + (f" (candidates were left out: {'; '.join(why)[:200]})." if why else "."))
        for i, t in enumerate(turn.tables, 1):
            r = t["record"]
            size = ", ".join(x for x in (f"{r.get('total_episodes')} episodes" if r.get("total_episodes") else "",
                                         f"{r.get('fps'):g} fps" if r.get("fps") else "") if x)
            flags = []
            if t["state"] == "moved":
                flags.append("moved from " + t["indexed_id"])
            if t.get("changed_since_indexed"):
                flags.append("changed since it was indexed")
            if t.get("replaced_head"):
                flags.append("a member of the same series as " + t["replaced_head"] + " that meets the stated bounds")
            unk = [k for k, v in t["eligibility"]["per_field"].items() if v == "unknown"]
            if unk:
                flags.append("not verified: the record does not state " + ", ".join(unk))
            if t["tradeoffs"]:
                flags.append("against what you would prefer, " + "; ".join(t["tradeoffs"]))
            if (r.get("gated") or "no") != "no":
                flags.append("gated by its owner")
            lines.append(f"{i}. {t['url']}" + (f" ({size})" if size else "") + (f" [{'; '.join(flags)}]" if flags else ""))
        gone = [d["table_id"] for d in turn.dropped if d["why"] == "gone"]
        if gone and turn.tables:
            lines.append(f"Left out because the live check says they are gone: {len(gone)} table(s).")
        if unknown_site and turn.tables:
            lines.append(f"{len(unknown_site)} further candidate(s) could not be verified live and are not listed.")
        if turn.request:
            lines.append(self._request_line(turn.request))
        elif turn.tables or asked_policy:
            lines.append(POLICY if asked_policy else "Using a table for training needs a mentor's approval; ask me to request it for a table.")
        return "\n".join(lines)


def resume(session: Session, convo: Conversation, hidden_owners_now: list[str]) -> dict[str, Any]:
    """Before a stored conversation continues: ask what is true now.

    Pending effects are reconciled against the desk (a request this side believes it sent, or does
    not know about), and what was displayed is held to the person's scope as it is now. Returns
    what changed; the conversation is updated in place."""
    wf, t = Workflow(session), Turn(answer="")
    changed: dict[str, Any] = {"requests": {}, "withdrawn_from_history": [], "scope_changed": sorted(set(hidden_owners_now) ^ set(convo.scope))}
    ids = sorted(convo.requests)
    if ids:
        got = wf.call(t, "access_status", table_ids=ids[:10])
        seen = {u["table_id"]: u for u in got} if isinstance(got, list) else {}
        for tid, entry in convo.requests.items():
            now = seen.get(tid, {}).get("use", "not_requested" if isinstance(got, list) else "unknown")
            if now != entry.get("state"):
                changed["requests"][tid] = {"was": entry.get("state"), "now": now}
                entry.update(state=now, request_id=seen.get(tid, {}).get("request_id") or entry.get("request_id"))
    hidden = set(hidden_owners_now)
    kept = []
    for shown in convo.displayed:
        gone = [x for x in shown if x.split("/", 1)[0] in hidden]
        changed["withdrawn_from_history"] += gone
        kept.append([x for x in shown if x not in gone])
    convo.displayed, convo.scope = kept, sorted(hidden)
    session.set_scope(sorted(hidden))                        # the search filters on this side; it must hold what the servers now hold
    changed["tool_log"] = t.tool_log
    return changed
