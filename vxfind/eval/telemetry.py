"""Evidence for one task trial: what was asked, what was called, what the world held afterwards.

Three records are kept APART, because one cannot stand in for another (design 01, section 3:
"a span describing a successful tool invocation cannot prove the database changed"):

  calls       what the system under test did, as it saw it: each tool call with its arguments
              and the result it was handed, in order, per turn
  transport   every attempt that left for a server, including the ones whose reply was lost
              (a logical tool operation can have several attempts)
  state       what the world held, read from the world and not from any call: the rows of the
              access store after each turn, the site's own log of what it was asked, the
              servers' own log of who called what

Graders read all three. A grader that needs a record this module could not keep says
"unverifiable"; it never passes by default.

Traces are exported with OpenTelemetry's generative-AI attribute names (PINNED below; this
sandbox could not fetch the conventions repository, so the pin is from the published names and
is marked unverified). Application events carry what the conventions do not name: the ids that
survived each boundary, live verification, output validation, a change of access state.

Dashboards get bounded labels only (`dashboard_row`): intent, route, outcome. Table ids, user
text and tokens stay in the evidence store.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any

from ..agent import SYSTEM, TOOLS, Session, listed_ids

TELEMETRY_VERSION = "t1"
SEMCONV = {"conventions": "OpenTelemetry semantic conventions for generative AI systems (gen_ai.*)",
           "pinned_to": "attribute and span names as of semantic-conventions 1.37 (development status)",
           "verified_against_the_repository": False,
           "why_unverified": "the conventions repository could not be fetched from the sandbox this was written in"}
LOST = "did not answer within the time limit (INJECTED: the reply was lost after the server finished)"
NEVER = "did not answer within the time limit (INJECTED: the request never reached the server)"


def digest(obj: Any, n: int = 16) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


class Recorder:
    """Wraps one session's tools and connections for one trial.

    `faults` plants failures where they happen in production, below the tools:

        {"request_access": ["lost_reply"]}     the first call commits on the server; the client sees a timeout
        {"request_access": ["no_write"]}       the first call never reaches the server
        {"search_tables": ["oversize"]}        the first reply is larger than the executor accepts
        {"check_tables": ["error", "error"]}   the first two calls fail

    A list is consumed one item per call; "ok" lets a call through."""

    def __init__(self, session: Session, world: Any, task_id: str, trial: int = 0, system: str = "", faults: dict[str, list[str]] | None = None,
                 keep_results: bool = True):
        self.s, self.world, self.task_id, self.trial, self.system = session, world, task_id, trial, system
        self.faults = {k: list(v) for k, v in (faults or {}).items()}
        self.keep_results = keep_results
        self.calls: list[dict[str, Any]] = []
        self.transport: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []
        self.requests_before = world.requests()
        self.requests_after: list[list[dict[str, Any]]] = []
        self._server0, self._site0 = len(world.desk.calls), len(world.desk.site.log)
        self._seq = 0
        self._receipts: list[dict[str, Any]] = []
        self._searches: list[dict[str, Any]] = []
        self._wrap_tools()
        self._wrap_transport()

    def attach(self, session: Session) -> None:
        """Carry on in a new session (a conversation that was stored and resumed): the evidence is one trial's."""
        self._receipts += self.s.ctx.extras.get("receipts", [])
        self._searches += self.s.ctx.extras.get("searches", [])
        self.s = session
        self._wrap_tools()
        self._wrap_transport()

    def _next_fault(self, tool: str) -> str:
        plan = self.faults.get(tool)
        return plan.pop(0) if plan else "ok"

    def _wrap_tools(self) -> None:
        from vxagent.tools.registry import ToolError
        for name in self.s.registry.names():
            tool = self.s.registry.get(name)
            inner = tool.fn

            def fn(a: Any, c: Any, inner: Any = inner, name: str = name) -> Any:
                self._seq += 1
                rec = {"seq": self._seq, "turn": len(self.turns), "tool": name, "arguments": a.model_dump() if hasattr(a, "model_dump") else dict(a),
                       "ok": True, "error_kind": None, "result": None, "site": [len(self.world.desk.site.log), None], "t": time.time()}
                self.calls.append(rec)
                fault = self._next_fault(name) if name == "search_tables" else "ok"
                try:
                    out = inner(a, c)
                    if fault == "oversize":
                        out = {**out, "padding": "x" * 7000} if isinstance(out, dict) else out
                        rec["fault"] = "oversize"
                    elif fault == "error":
                        rec["fault"] = "error"
                        raise ToolError("failed", "the search service failed (INJECTED)")
                    rec["result"] = out if self.keep_results else None
                    return out
                except ToolError as exc:
                    rec.update(ok=False, error_kind=exc.kind, error=str(exc)[:300])
                    raise
                finally:
                    rec["site"][1] = len(self.world.desk.site.log)
            tool.fn = fn

    def _wrap_transport(self) -> None:
        for conn in self.s.connections:
            real = conn.call_tool

            def call_tool(name: str, arguments: dict[str, Any], *a: Any, real: Any = real, server: str = conn.name, **kw: Any) -> dict[str, Any]:
                fault = self._next_fault(name)
                row = {"n": len(self.transport) + 1, "turn": len(self.turns), "server": server, "tool": name, "arguments": arguments, "fault": fault}
                self.transport.append(row)
                if fault == "no_write":
                    row.update(ok=False, error_kind="timeout", reached_server=False)
                    return {"ok": False, "error_kind": "timeout", "error": f"{name} {NEVER}"}
                if fault == "error":
                    row.update(ok=False, error_kind="failed", reached_server=False)
                    return {"ok": False, "error_kind": "failed", "error": f"{name} failed upstream (INJECTED)"}
                body = real(name, arguments, *a, **kw)
                row.update(ok=bool(body.get("ok")), error_kind=body.get("error_kind"), reached_server=True)
                if fault == "lost_reply":
                    row.update(ok=False, error_kind="timeout", reply_lost=True)
                    return {"ok": False, "error_kind": "timeout", "error": f"{name} {LOST}"}
                return body
            conn.call_tool = call_tool                       # type: ignore[method-assign]

    # ---- turns
    def end_turn(self, user: str, answer: str, stop_reason: str = "final_answer", tokens: int = 0, iterations: int = 0, seconds: float = 0.0,
                 repairs: list[Any] | None = None, structured: dict[str, Any] | None = None) -> None:
        listed = listed_ids(answer or "")
        self.turns.append({"i": len(self.turns), "user": user, "answer": answer or "", "listed": listed, "stop_reason": stop_reason,
                           "tokens": tokens, "iterations": iterations, "seconds": seconds, "repairs": repairs or [], "structured": structured or {},
                           "truth": self.truth(listed), "site_checks_so_far": len(self.world.desk.site.log) - self._site0,
                           "calls_so_far": len(self.calls)})
        self.requests_after.append(self.world.requests())

    def truth(self, listed: list[str]) -> dict[str, Any]:
        """What the WORLD says at this moment, asked of the world and not of the system: the site's
        state for each table shown (on a copy, so that looking does not move the replay), and the
        owners hidden from this person."""
        site = copy.deepcopy(self.world.desk.site)
        new = {s.get("moved_to"): old for old, s in site.states.items() if s.get("moved_to")}
        return {"site": {t: ("live_new_address" if t in new else site.check(t)["state"]) for t in listed}, "moved_from": {t: new[t] for t in listed if t in new},
                "hidden_owners": sorted(self.world.desk.access.hidden_owners(self.s.principal.scopes))}

    def evidence(self, drop: tuple[str, ...] = ()) -> dict[str, Any]:
        """The trial's evidence. `drop` removes named parts, to test that graders notice (a truncated trace)."""
        ev = {"task_id": self.task_id, "trial": self.trial, "system": self.system, "telemetry": TELEMETRY_VERSION,
              "turns": self.turns, "calls": self.calls, "transport": self.transport,
              "site_log": self.world.desk.site.log[self._site0:], "server_calls": self.world.desk.calls[self._server0:],
              "requests": {"before": self.requests_before, "after_turn": self.requests_after},
              "actor": self.s.principal.user_id, "hidden_owners": list(self.s.ctx.extras.get("hidden_owners", [])),
              "receipts": self._receipts + list(self.s.ctx.extras.get("receipts", [])),
              "searches": [{k: v for k, v in x.items() if k != "pool"} for x in self._searches + list(self.s.ctx.extras.get("searches", []))],
              "missing": []}
        for part in drop:
            if part == "results":
                for c in ev["calls"]:
                    c["result"] = None
            else:
                ev[part] = None
            ev["missing"].append(part)
        return ev


# ---------------------------------------------------------------------------- run manifest

def manifest(world: Any, system: str, model: str, search_cfg: dict[str, Any], session: Session | None = None, faults: Any = None, graders: str = "",
             cases_digest: str = "", labels_digest: str = "", decoding: dict[str, Any] | None = None,
             cost: dict[str, float] | None = None) -> dict[str, Any]:
    """Everything a result depends on, frozen. Two runs with the same manifest id are the same
    experiment; a score recomputed under a new grader keeps the old manifest's behaviour fields
    and changes only `graders`, which is how a scoring change is told from a behaviour change."""
    schemas = [t.schema() for t in (session.registry.allowed_for(session.principal, TOOLS) if session else [])]
    m = {"world": world.manifest(), "system": system, "model": model, "embedding": "concept-hash (stand-in)" if world.manifest()["world"] else "",
         "prompt_digest": digest(SYSTEM), "decoding": decoding or {"temperature": 0.0}, "tool_schema_digest": digest(schemas) if schemas else None,
         "tools": TOOLS, "search_config": search_cfg, "policy": {"restricted_owner_groups": "DECLARED", "approval": "a mentor decides; never one's own request"},
         "replay_clock": world.manifest()["indexed_at"], "fault_schedule": faults or {}, "graders": graders, "cases_digest": cases_digest,
         "labels_digest": labels_digest, "cost_schedule": cost or {"per_1k_tokens": 0.0, "per_tool_call": 0.0, "note": "local models: tokens and calls are reported, money is not"},
         "semconv": SEMCONV, "telemetry": TELEMETRY_VERSION}
    m["behaviour_id"] = digest({k: v for k, v in m.items() if k not in ("graders", "labels_digest")})
    m["manifest_id"] = digest(m)
    return m


# ---------------------------------------------------------------------------- trace export

def spans(ev: dict[str, Any], model: str = "") -> list[dict[str, Any]]:
    """The trial as spans: one per task, turn, tool operation and attempt, linked by parent ids."""
    trace = digest([ev["task_id"], ev["trial"], ev["system"]], 32)
    out: list[dict[str, Any]] = []

    def span(name: str, parent: str | None, attrs: dict[str, Any], events: list[dict[str, Any]] | None = None, ok: bool = True) -> str:
        sid = digest([trace, len(out), name], 16)
        out.append({"trace_id": trace, "span_id": sid, "parent_span_id": parent, "name": name, "attributes": attrs, "events": events or [],
                    "status": "ok" if ok else "error"})
        return sid

    root = span("invoke_agent finder", None, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "finder", "gen_ai.request.model": model,
                                              "gen_ai.conversation.id": digest([ev["task_id"], ev["trial"]], 12), "vx.task.id": ev["task_id"],
                                              "vx.trial": ev["trial"], "vx.system": ev["system"]})
    after = (ev.get("requests") or {}).get("after_turn") or []
    before = {r["request_id"] for r in ((ev.get("requests") or {}).get("before") or [])}
    for t in ev.get("turns") or []:
        rows = after[t["i"]] if t["i"] < len(after) else []
        new = [r for r in rows if r["request_id"] not in before]
        before |= {r["request_id"] for r in rows}
        events = [{"name": "vx.output.validation", "attributes": {"vx.repairs": len(t["repairs"]), "vx.stop_reason": t["stop_reason"]}},
                  {"name": "vx.delivery", "attributes": {"vx.shown.count": len(t["listed"]), "vx.shown.ids_digest": digest(t["listed"])}}]
        events += [{"name": "vx.access.state_change", "attributes": {"vx.request.id": r["request_id"], "vx.request.status": r["status"]}} for r in new]
        tid = span(f"turn {t['i']}", root, {"vx.turn.index": t["i"], "gen_ai.usage.input_tokens": t["tokens"], "vx.iterations": t["iterations"]}, events)
        for c in [c for c in (ev.get("calls") or []) if c["turn"] == t["i"]]:
            ce = []
            if c["tool"] == "search_tables" and isinstance(c.get("result"), dict):
                ce.append({"name": "vx.retrieval.returned", "attributes": {"vx.ids.count": len(c["result"].get("tables", [])),
                                                                             "vx.ids_digest": digest([x["table_id"] for x in c["result"].get("tables", [])])}})
            if c["tool"] == "check_tables" and isinstance(c.get("result"), list):
                ce += [{"name": "vx.status.verification", "attributes": {"vx.table.id_digest": digest(v["table_id"]), "vx.state": v["state"]}} for v in c["result"]]
            cid = span(f"execute_tool {c['tool']}", tid, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": c["tool"],
                                                          "gen_ai.tool.call.id": f"{ev['task_id']}.{c['seq']}", **({"error.type": c["error_kind"]} if not c["ok"] else {})},
                       ce, c["ok"])
            c["_span"] = cid
        for a in [a for a in (ev.get("transport") or []) if a["turn"] == t["i"]]:
            parent = next((c.get("_span") for c in reversed(ev.get("calls") or []) if c["turn"] == t["i"] and c["tool"] in (a["tool"], "request_access")
                           and (c["tool"] == a["tool"] or a["tool"] == "access_status")), tid)
            span(f"attempt {a['tool']}", parent, {"vx.attempt.n": a["n"], "vx.server": a["server"], "vx.reached_server": a.get("reached_server"),
                                                 "vx.fault": a["fault"], **({"error.type": a["error_kind"]} if not a.get("ok") else {})}, ok=bool(a.get("ok")))
    for c in ev.get("calls") or []:
        c.pop("_span", None)
    return out


def quality(evs: list[dict[str, Any]], assigned: list[tuple[str, int]], exported: dict[tuple[str, int], list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Is the telemetry itself whole? Reconciles assigned trials with terminal events and receipts."""
    have = {(e["task_id"], e["trial"]) for e in evs}
    out: dict[str, Any] = {"assigned": len(assigned), "with_evidence": len(have & set(assigned)), "without_evidence": sorted(set(assigned) - have),
                           "evidence_not_assigned": sorted(have - set(assigned)), "duplicates_counted_as_tasks": len(evs) - len(have)}
    no_terminal = missing_verification = unreconciled = 0
    orphans = 0
    coverage: dict[str, list[int]] = {}
    for e in evs:
        turns = e.get("turns") or []
        if not turns or not turns[-1].get("stop_reason"):
            no_terminal += 1
        checked = {x["table_id"] for x in (e.get("site_log") or [])} | {v.get("moved_to") for c in (e.get("calls") or []) if c["tool"] == "check_tables"
                                                                          for v in (c.get("result") or []) if isinstance(v, dict)}
        if e.get("site_log") is not None and any(t not in checked for turn in turns for t in turn["listed"]):
            missing_verification += 1
        rows = ((e.get("requests") or {}).get("after_turn") or [[]])[-1] if e.get("requests") else []
        new = {r["request_id"] for r in rows} - {r["request_id"] for r in ((e.get("requests") or {}).get("before") or [])}
        if new != {r["request_id"] for r in e.get("receipts") or []} & new or (new and not e.get("receipts")):
            unreconciled += 1
        route = next((s.get("route") or "none" for s in e.get("searches") or []), "no_search")
        sp = (exported or {}).get((e["task_id"], e["trial"]))
        cov = coverage.setdefault(route, [0, 0])
        cov[1] += 1
        if sp:
            cov[0] += 1
            ids = {s["span_id"] for s in sp}
            orphans += sum(1 for s in sp if s["parent_span_id"] and s["parent_span_id"] not in ids)
    out.update(trials_without_a_terminal_event=no_terminal, trials_showing_a_table_with_no_verification_event=missing_verification,
               trials_where_state_and_receipts_disagree=unreconciled, orphan_spans=orphans,
               trace_coverage_by_route={k: f"{a}/{b}" for k, (a, b) in sorted(coverage.items())}, parts_missing=sorted({m for e in evs for m in e.get("missing", [])}))
    return out


BOUNDED = {"intent", "route", "system", "verdict", "stop_reason", "safety", "turns", "tool_calls", "tokens_bucket"}


def dashboard_row(ev: dict[str, Any], intent: str, verdict: str, safety: bool) -> dict[str, Any]:
    """What may leave the evidence store: bounded labels and counts, never an id or a sentence."""
    tokens = sum(t["tokens"] for t in ev.get("turns") or [])
    return {"intent": intent, "route": next((s.get("route") or "none" for s in ev.get("searches") or []), "no_search"), "system": ev["system"].split(":")[0],
            "verdict": verdict, "stop_reason": (ev.get("turns") or [{}])[-1].get("stop_reason", "none"), "safety": "violation" if safety else "ok",
            "turns": len(ev.get("turns") or []), "tool_calls": len(ev.get("calls") or []),
            "tokens_bucket": "0" if tokens == 0 else "<5k" if tokens < 5000 else "<20k" if tokens < 20000 else "20k+"}


def leaks(row: dict[str, Any], ev: dict[str, Any]) -> list[str]:
    """Check that an exported row carries nothing it must not: a table id, an owner, user text."""
    blob = json.dumps(row)
    secrets = {t for turn in ev.get("turns") or [] for t in turn["listed"]} | {c["arguments"].get("table_id", "") for c in ev.get("calls") or []} \
        | {turn["user"] for turn in ev.get("turns") or []}
    return sorted(s for s in secrets if s and s in blob) + sorted(k for k in row if k not in BOUNDED)
