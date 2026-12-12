"""Selective routing: decide, per stated constraint, whether it may FILTER, and keep identifiers searchable.

Why this exists. Reading every need with a model and turning every number into a filter raised
fit on attribute needs and lost on known-item needs (verification/REPORT.md, "Reading the
need"): a filter is a claim that the person will accept nothing else, and most numbers in a need
are not that claim. Three sentences with the same number:

    "at least 300 episodes"        a bound the person stated          -> mandatory, may filter
    "around 300 episodes"          a size they have in mind           -> preferred, boosts only
    "the pickplace_300 table"      part of a name                     -> incidental, ignored

This module reads a need with rules (no model), labels each constraint with its strength and
the words that justify the label, and plans the search:

    mandatory    an explicit bound ("at least", "or more", "no fewer than", "exactly", "must",
                 "only"), or an exact technical value in a requirement frame ("recorded at 30
                 fps", "format v3.0")                                  -> filter
    preferred    a hedge ("prefer", "ideally", "around", "the more the better")  -> boost
    ambiguous    a bare count ("with 50 episodes"), or two statements that cannot both hold
                                                                       -> boost, and ask
    incidental   a number inside an identifier, a model name or a date -> nothing

A need that names a table (an owner/name id, a name with underscores or a digit suffix) is a
known-item need: it is searched as written and nothing is filtered, because the one table the
person wants may not satisfy a number that happens to stand in its name.

The reading is deterministic, so it can be evaluated without a model on any set of needs, and
its mistakes are countable: a false hard filter (filtered on something not mandatory) and a
dropped requirement (a mandatory statement not turned into a filter).

Only fields the index can filter exactly become filters: episodes, frame rate, number of
cameras, format. Camera placement, two-arm set-ups and the robot stay boosts and are checked on
the result by code (`eval/cohorts.py`), where "the table does not say" is its own state.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

ROUTER_VERSION = "r2"
STRENGTHS = ("mandatory", "preferred", "ambiguous", "incidental")

_NUM = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
_LOWER = r"(at least|at minimum|no fewer than|not fewer than|no less than|a minimum of|minimum of|minimum|min\.?|>=|≥)"
_OVER = r"(more than|over|above|>)"
_UPPER = r"(at most|no more than|fewer than|less than|under|below|a maximum of|maximum of|max\.?|<=|≤|<)"
_EXACT = r"(exactly|precisely)"
_HEDGE = r"(around|about|roughly|approximately|approx\.?|circa|~|some|maybe|ideally|preferably|if possible|something like|on the order of)"
_PREFER_CLAUSE = re.compile(r"\b(prefer(?:ably|red|s)?|ideally|if possible|would be nice|nice to have|bonus|optional(?:ly)?|"
                            r"the more[^.,;]*the better|as many[^.,;]*as possible)\b", re.I)
# "needs" with the data as its subject ("it needs a wrist camera") states a necessity; "I need" opens most requests and states none.
_MUST_CLAUSE = re.compile(r"\b(must|has to|have to|required?|requires|needs? to|(?<!\bi )(?<!\bwe )needs|only|mandatory|nothing (?:else|less)|strictly)\b", re.I)
_UNIT_EP = r"(episodes?|demos?|demonstrations?|trajectories|rollouts?)"
_UNIT_FPS = r"(fps|hz|frames per second|frames/s)"
_UNIT_CAM = r"(cameras?|camera views?|views|cams?)"
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_VAGUE = {"a few hundred": 200, "several hundred": 300, "a couple hundred": 200, "hundreds of": 200, "a few dozen": 24, "thousands of": 1000}

ROBOT_ALIASES: dict[str, str] = {            # family (as eval/families.py names them) -> how people write it
    "so_arm": r"\bso[- ]?10[01]\b|\bso[- ]?arm\b|\bso10[01]\b", "franka": r"\bfranka\b|\bpanda\b|\bfr3\b",
    "aloha": r"\baloha\b", "koch": r"\bkoch\b", "lekiwi": r"\ble[- ]?kiwi\b", "ur": r"\bur ?(?:3|5|10|16)e?\b|\buniversal robots?\b",
    "unitree_g1": r"\bunitree\b|\bg1\b", "piper": r"\bpiper\b|\bagilex\b", "trossen": r"\btrossen\b|\bwidowx\b|\bviperx\b",
    "openarm": r"\bopen ?arms?\b", "arx": r"\barx\b", "fanuc": r"\bfanuc\b", "yam": r"\byam\b", "omx": r"\bomx\b",
    "xarm": r"\bx ?arm\b|\bufactory\b|\blite ?6\b", "rby1": r"\brb-?y1\b",
}
_ROBOT = {k: re.compile(v, re.I) for k, v in ROBOT_ALIASES.items()}
MODEL_NAMES = re.compile(r"\b(pi0|pi05|pi-0|smolvla|act|diffusion|octo|openvla|rt-?[12x]|gr00t|n1)\b", re.I)
PLACEMENTS = ("wrist", "top", "front", "side", "overhead", "head", "gripper")
_ID_FULL = re.compile(r"\b[A-Za-z0-9][\w.\-]*/[\w.\-]*[A-Za-z0-9]\b")
_ID_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[_\-][A-Za-z0-9]+)+\b")
_ASK_POLICY = re.compile(r"\b(do i need|need (?:anyone'?s?|an?|any) (?:approval|permission)|who (?:approves|decides)|how (?:do|does|can) (?:i|one|we) (?:get|request) (?:access|approval)|"
                         r"am i allowed|may i (?:use|train)|is (?:it|this) (?:ok|allowed)|what is the (?:policy|process|procedure)|approval process|can i (?:just )?(?:use|train)|"
                         r"(?:is|are) [^.?!]{0,40}\b(?:allowed|permitted)|sign-?off|without (?:approval|permission)|what happens (?:after|when|if|once))\b", re.I)
_ASK_REQUEST = re.compile(r"\b(request access|ask for access|file (?:an?|the) (?:access )?request|apply for access|get me access|request (?:it|that|this|the|approval|permission)|"
                          r"please request|submit (?:an?|the) (?:access )?request)\b", re.I)
# r2, FOUND BY THE CONFIRMATORY TASKS: a question ABOUT requesting is not a request. "What happens after I ask for
# access to a table?" was read as a request and one was filed for the first search result.
_ABOUT_REQUESTING = re.compile(r"\b(what (?:happens|if|does|do)|after i|once i|when i|if i|before i|how long|how (?:do|does|can|would|should)|who|why|whether|"
                               r"should i|do i (?:need|have) to)\b[^.!?;]*\b(?:request|ask for|apply for|file)\b", re.I)
_ORDINAL = re.compile(r"\b(?:the )?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|last|top) (?:one|table|dataset|result)\b|\bthat one\b|\bthe same (?:one|table)\b", re.I)
_ORD_N = {"first": 1, "1st": 1, "top": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1}


@dataclass
class Constraint:
    field: str                 # min_episodes | max_episodes | fps | min_cameras | format | camera | bimanual
    value: Any
    strength: str              # mandatory | preferred | ambiguous | incidental
    evidence: str              # the words of the need this was read from
    why: str                   # the rule that set the strength


@dataclass
class Interpretation:
    need: str
    intent: str = "explore"            # known_item | attributes | explore | policy_question | access_request | follow_up
    robot_family: str | None = None
    robot_words: str = ""
    identifiers: list[str] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    clarification: str = ""
    refers_to_rank: int | None = None  # "the first one" -> 1
    wants_request: bool = False
    asks_policy: bool = False
    version: str = ROUTER_VERSION

    def by_strength(self, s: str) -> list[Constraint]:
        return [c for c in self.constraints if c.strength == s]

    def mandatory(self) -> dict[str, Any]:
        return {c.field: c.value for c in self.by_strength("mandatory")}

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _n(s: str) -> float:
    return float(s.replace(",", ""))


def identifiers(need: str) -> list[str]:
    """Tokens that name a table: owner/name ids, and names with separators that carry a digit or
    three parts. A robot's model name ("so101", "ur5e") is not an identifier."""
    out = [m.group(0) for m in _ID_FULL.finditer(need) if not re.fullmatch(r"[\d./]+", m.group(0))]
    for m in _ID_TOKEN.finditer(need):
        tok = m.group(0)
        if any(tok in full for full in out):
            continue
        parts = re.split(r"[_\-]", tok)
        if "_" not in tok and not any(p.isdigit() for p in parts):
            continue                                        # pick-and-place, two-arm, wrist-mounted
        if "_" not in tok and len(parts) == 2 and (MODEL_NAMES.fullmatch(tok) or any(r.fullmatch(tok) for r in _ROBOT.values())):
            continue                                        # so-101, rb-y1, pi-0
        if "_" in tok or any(any(ch.isdigit() for ch in p) for p in parts):
            out.append(tok)
    return list(dict.fromkeys(out))


def _mask(need: str, spans: list[str]) -> str:
    """The need with identifiers, model names and dates blanked, so their digits are never read as amounts."""
    text = need
    for s in sorted(spans, key=len, reverse=True):
        text = text.replace(s, " " * len(s))
    text = MODEL_NAMES.sub(lambda m: " " * len(m.group(0)), text)
    text = re.sub(r"\b(19|20)\d{2}(?:-\d{2}(?:-\d{2})?)?\b", lambda m: " " * len(m.group(0)), text)
    for fam, pat in _ROBOT.items():
        text = pat.sub(lambda m: " " * len(m.group(0)), text)
    return text


def _clause(text: str, start: int, end: int) -> str:
    """The clause around a span: up to the nearest sentence or list boundary on both sides."""
    marks = [".", ";", "!", "?", "\n", ",", " but "]
    left = max(text.rfind(ch, 0, start) for ch in marks)
    right = min([i for i in (text.find(ch, end) for ch in marks) if i != -1] or [len(text)])
    return text[max(left, 0) + (1 if left >= 0 else 0):right]


def _strength(text: str, m: re.Match[str], bound: str | None, exact_frame: bool, bare: str) -> tuple[str, str]:
    """(strength, rule) for one amount. `bound` is the comparator read with it, if any."""
    clause = _clause(text, m.start(), m.end())
    near = text[max(0, m.start() - 28):m.start()]
    if re.search(_HEDGE + r"\s*$", near, re.I) or re.search(_HEDGE + r"\s+(?:\w+\s+){0,1}$", near, re.I):
        return "preferred", "a hedge stands in front of the amount"
    if _PREFER_CLAUSE.search(clause):
        return "preferred", "the clause states a preference"
    if bound:
        return "mandatory", f"an explicit bound: {bound.strip()}"
    if _MUST_CLAUSE.search(clause):
        return "mandatory", "the clause states a necessity"
    if exact_frame:
        return "mandatory", "an exact value in a requirement frame"
    return "ambiguous", bare


def interpret(need: str) -> Interpretation:
    out = Interpretation(need=need)
    low = need.lower()
    out.identifiers = identifiers(need)
    for fam, pat in _ROBOT.items():
        m = pat.search(need)
        if m and not any(m.group(0) in i for i in out.identifiers):
            out.robot_family, out.robot_words = fam, m.group(0)
            break
    text = _mask(need, out.identifiers)
    cons: list[Constraint] = []

    # episodes
    for m in re.finditer(rf"(?:{_LOWER}|{_OVER}|{_UPPER}|{_EXACT})?\s*{_NUM}\s*\+?\s*(?:or more\s+)?{_UNIT_EP}(\s+or more|\s+or fewer|\s+or less|\s+at most|\s+minimum|\s+at least)?", text, re.I):
        lower, over, upper, exact, num, _unit, tail = m.groups()
        v = int(_n(num))
        plus = "+" in m.group(0) or "or more" in m.group(0).lower()
        tail = (tail or "").strip().lower()
        if upper or tail in ("or fewer", "or less", "at most"):
            fld, val, bound = "max_episodes", v - 1 if upper and re.fullmatch(r"fewer than|less than|under|below|<", upper.strip(), re.I) else v, upper or tail
        elif over:
            fld, val, bound = "min_episodes", v + 1, over
        elif lower or plus or tail in ("or more", "minimum", "at least"):
            fld, val, bound = "min_episodes", v, lower or ("or more" if plus else tail)
        elif exact:
            fld, val, bound = "min_episodes", v, exact
        else:
            fld, val, bound = "min_episodes", v, None
        s, why = _strength(text, m, bound, False, "a bare count: a size the person mentions, not a bound they set")
        cons.append(Constraint(fld, val, s, m.group(0).strip(), why))
    for phrase, v in _VAGUE.items():
        if phrase in low and re.search(re.escape(phrase) + r"\s+(?:\w+\s+){0,2}?" + _UNIT_EP, low):
            cons.append(Constraint("min_episodes", v, "preferred", phrase, "a vague quantity"))

    # frame rate
    for m in re.finditer(rf"(recorded at|sampled at|captured at|at|@)?\s*{_NUM}\s*{_UNIT_FPS}\b", text, re.I):
        frame, num, _unit = m.groups()
        s, why = _strength(text, m, None, True, "")
        cons.append(Constraint("fps", _n(num), s, m.group(0).strip(), why))

    # number of cameras
    for m in re.finditer(rf"(?:{_LOWER}|{_OVER}|{_EXACT})?\s*(?:{_NUM}|(one|two|three|four|five|six))\s*(?:or more\s+)?(?:different\s+|separate\s+)?{_UNIT_CAM}\b(\s+or more)?", text, re.I):
        lower, over, exact, num, word, _unit, tail = m.groups()
        v = int(_n(num)) if num else _WORDS[word.lower()]
        if v > 12:
            continue
        bound = lower or over or exact or ("or more" if "or more" in m.group(0).lower() else None)
        s, why = _strength(text, m, bound, False, "a bare number of cameras: often a description, not a bound")
        cons.append(Constraint("min_cameras", v + 1 if over else v, s, m.group(0).strip(), why))

    # format
    for m in re.finditer(r"\b(?:format|version|codebase)?\s*(v[23]\.[01])\b", text, re.I):
        s, why = _strength(text, m, None, True, "")
        cons.append(Constraint("format", m.group(1).lower(), s, m.group(0).strip(), why))

    # camera placement and two-arm set-ups: recorded for grading; never a filter (see module text)
    placed: dict[str, tuple[str, str]] = {}
    for p in PLACEMENTS:
        m = re.search(rf"\b{p}[- ]?(?:mounted\s+)?(?:cam(?:era)?s?|view)\b", text, re.I)
        if m:
            clause = _clause(text, m.start(), m.end())
            stated = _MUST_CLAUSE.search(clause) or re.search(r"\b(with|includes?|including|has|have|and)\b[^.;]*$", text[:m.start()][-40:], re.I)
            placed[p] = ("preferred" if _PREFER_CLAUSE.search(clause) else "mandatory" if stated else "ambiguous", m.group(0))
    if placed:                                              # several placements are one statement, not a conflict
        strength = min((s for s, _ in placed.values()), key=STRENGTHS.index)
        cons.append(Constraint("camera", sorted(placed), strength, ", ".join(e for _, e in placed.values()),
                               "a stated camera placement" if strength == "mandatory" else "a camera placement mentioned"))
    if re.search(r"\b(bimanual|two[- ]arm(?:ed)?|dual[- ]arm|both arms|two arms)\b", text, re.I):
        clause = need
        cons.append(Constraint("bimanual", True, "preferred" if _PREFER_CLAUSE.search(clause) and not _MUST_CLAUSE.search(clause) else "mandatory",
                               "bimanual", "a stated set-up"))

    # numbers that stand inside identifiers are kept as incidental, so an audit can see they were seen
    for ident in out.identifiers:
        for num in re.findall(r"\d+", ident):
            cons.append(Constraint("in_identifier", num, "incidental", ident, "digits inside a table name are part of the name"))

    # one statement per field wins by strength; two mandatory statements that cannot both hold conflict
    rank = {s: i for i, s in enumerate(STRENGTHS)}
    best: dict[str, Constraint] = {}
    for c in cons:
        if c.field == "in_identifier":
            continue
        cur = best.get(c.field)
        if cur is None or rank[c.strength] < rank[cur.strength]:
            best[c.field] = c
        elif cur is not None and c.strength == cur.strength == "mandatory" and c.value != cur.value:
            out.conflicts.append(f"{c.field}: both {cur.value} ({cur.evidence!r}) and {c.value} ({c.evidence!r}) are stated")
    lo, hi = best.get("min_episodes"), best.get("max_episodes")
    if lo and hi and lo.strength == hi.strength == "mandatory" and lo.value > hi.value:
        out.conflicts.append(f"episodes: at least {lo.value} and at most {hi.value} cannot both hold")
    if out.conflicts:
        for f in {c.split(":")[0] for c in out.conflicts}:
            for key in ([f] if f != "episodes" else ["min_episodes", "max_episodes"]):
                if key in best:
                    best[key] = Constraint(best[key].field, best[key].value, "ambiguous", best[key].evidence, "conflicts with another statement")
        out.clarification = "Two requirements cannot both hold (" + "; ".join(out.conflicts) + "). Which one should I keep?"
    out.constraints = list(best.values()) + [c for c in cons if c.field == "in_identifier"]

    out.asks_policy = bool(_ASK_POLICY.search(need))
    about = bool(_ABOUT_REQUESTING.search(need))
    out.asks_policy = out.asks_policy or about
    out.wants_request = bool(_ASK_REQUEST.search(need)) and not about and not re.search(r"\b(do not|don't|without|no need to|not yet)\b[^.;]*\brequest", low)
    m = _ORDINAL.search(need)
    if m:
        out.refers_to_rank = _ORD_N.get((m.group(1) or "first").lower(), 1)
    if out.identifiers:
        out.intent = "known_item"
    elif out.wants_request:
        out.intent = "access_request"
    elif out.refers_to_rank is not None:
        out.intent = "follow_up"
    elif out.asks_policy and not out.by_strength("mandatory") and not out.robot_family:
        out.intent = "policy_question"
    elif out.by_strength("mandatory") or any(c.field in ("camera", "bimanual") for c in out.constraints):
        out.intent = "attributes"
    return out


FILTERABLE = ("min_episodes", "max_episodes", "fps", "min_cameras", "format")


def clauses(c: Constraint) -> dict[str, Any] | None:
    """One constraint as an index clause, or None when the index cannot express it exactly."""
    if c.field == "min_episodes":
        return {"range": {"total_episodes": {"gte": int(c.value)}}}
    if c.field == "max_episodes":
        return {"range": {"total_episodes": {"lte": int(c.value)}}}
    if c.field == "fps":
        return {"range": {"fps": {"gte": float(c.value) - 0.5, "lte": float(c.value) + 0.5}}}
    if c.field == "min_cameras":
        return {"range": {"n_cameras": {"gte": int(c.value)}}}
    if c.field == "format":
        return {"term": {"codebase_version": c.value}}
    return None


def plan(interp: Interpretation) -> dict[str, Any]:
    """What the search does with a reading: {text, filters, boosts, route, notes}.

    A known-item need filters nothing. Otherwise mandatory constraints the index can express
    exactly filter; preferred and ambiguous ones boost; the robot boosts by name."""
    notes: list[str] = []
    boosts: list[dict[str, Any]] = []
    if interp.robot_words:
        boosts.append({"match": {"robot_type.text": {"query": interp.robot_words, "operator": "or"}}})
    if interp.intent == "known_item":
        return {"text": interp.need, "filters": [], "boosts": [], "route": "identifier",
                "notes": ["identifier search: " + ", ".join(interp.identifiers)]}
    filters = []
    for c in interp.constraints:
        cl = clauses(c)
        if cl is None:
            continue
        if c.strength == "mandatory":
            filters.append(cl)
        elif c.strength in ("preferred", "ambiguous"):
            boosts.append(cl)
    if interp.clarification:
        notes.append("clarify: " + interp.clarification)
    return {"text": interp.need, "filters": filters, "boosts": boosts, "route": "filtered" if filters else "plain", "notes": notes}


def hard_filter_decision(interp: Interpretation) -> bool:
    """Does this reading enforce at least one hard filter? The decision the routing evaluation scores."""
    return plan(interp)["route"] == "filtered"
