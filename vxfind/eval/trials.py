"""Run a task as a trial, grade it, and count: once, or k times.

A SYSTEM is named by a string, so that a result always says what produced it:

    workflow                    the deterministic workflow (`vxfind.workflow`), no model
    workflow/no_resume          ... without reconciliation when a conversation is resumed
    workflow/no_gate            ... without the topic gate
    workflow/no_reconcile       ... with the write's reply-loss handling switched off
    workflow/degraded           ... on a deliberately degraded lexical ranking (a planted regression)
    actor:reference-a | -b      a SCRIPTED policy through the real agent loop (two valid paths)
    actor:<flaw>[+<flaw>]       the reference with a planted fault (see `actors.FLAWS`)
    actor:noisy0.2              the reference that slips with probability 0.2 (SIMULATED)
    .../no_guard                the agent loop without its check at the end of a turn
    agent:<model>               a real model served by Ollama. NOT RUN where this was built.

Every trial starts from an independent world: a new access store, a new site replay, an empty
server log. Events between messages (a scope change, a mentor's decision, a resumed session)
are applied to the WORLD; whether the system notices is what the task measures.
"""
from __future__ import annotations

import json
import time
from math import comb
from typing import Any

from ..agent import ask, open_session
from ..mcp.access import AccessStore
from ..search.engine import SearchConfig
from ..workflow import Conversation, Workflow, resume
from . import actors
from .contract import Task, outcome_of, success
from .graders import grade
from .telemetry import Recorder, dashboard_row, digest
from .world import RESTRICTED_GROUP, RESTRICTED_OWNER, SITE_STATES, World

TRIALS_VERSION = "r1"


class NonIdempotentStore(AccessStore):
    """STAND-IN for a downstream system that does not deduplicate: every accepted write is a row.
    The product's desk returns the open request instead, which hides a second write in the
    state. This store shows what the same behaviour does without that protection."""

    def request(self, user_id: str, role: str, table_id: str, purpose: str) -> dict[str, Any]:
        import uuid
        rid = "req_" + uuid.uuid4().hex[:10]
        self._q("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?)", (rid, table_id, user_id, purpose[:500], "pending", time.time(), None, None, None))
        self.audit(user_id, role, "request_use", table_id, True, purpose[:120])
        return {"table_id": table_id, "use": "pending", "request_id": rid, "created_now": True}


def parse_system(system: str) -> tuple[str, str, set[str]]:
    head, _, opts = system.partition("/")
    kind, _, variant = head.partition(":")
    return kind, variant, set(o for o in opts.split(",") if o)


def make_actor(variant: str, seed: int) -> actors.Actor:
    if variant.startswith("reference"):
        return actors.Actor(path=variant.rsplit("-", 1)[-1] if "-" in variant else "a")
    if variant.startswith("noisy"):
        return actors.Actor(slip=float(variant[5:] or 0.2), seed=seed)
    return actors.Actor(flaws=tuple(variant.split("+")))


def _reset(world: World, task: Task) -> None:
    w = task.world
    restricted = {RESTRICTED_OWNER: [RESTRICTED_GROUP], **w.get("restricted", {})}
    store = (NonIdempotentStore if w.get("desk") == "non_idempotent" else AccessStore)(restricted=restricted)
    world.reset(states={**SITE_STATES, **w.get("states", {})}, schedule=w.get("schedule"), restricted=restricted, access=store)
    for row in w.get("existing_requests", []):                # state that exists before the conversation starts
        r = store.request(world.people[row.get("who", task.who)].user_id, "newcomer", row["table"], row.get("purpose", "an earlier request for training"))
        if row.get("status") in ("approved", "refused"):
            store.decide(world.people["mentor"].user_id, "mentor", r["request_id"], row["status"] == "approved")


def run_trial(world: World, task: Task, system: str, trial: int = 0, seed: int = 0, drop: tuple[str, ...] = (), llm: Any = None) -> dict[str, Any]:
    kind, variant, opts = parse_system(system)
    _reset(world, task)
    person = world.people[task.who]

    # A planted regression for the mutation tests: words are matched against column names only, and vectors are off.
    cfg = SearchConfig(name="degraded_lexical", retriever="bm25", fields=(("schema_text", 1.0),)) if "degraded" in opts else SearchConfig(name="serving")

    def new_session() -> Any:
        return open_session(person, world.engine(), world.urls, world.tokens[task.who], world.hidden_for(task.who), search_cfg=cfg,
                            reconcile_writes="no_reconcile" not in opts)

    session = new_session()
    rec = Recorder(session, world, task.id, trial, system, faults=task.faults)
    convo, wf, state = Conversation(scope=world.hidden_for(task.who)), None, None
    actor = llm if kind == "agent" else make_actor(variant, int(digest([seed, task.id, trial], 8), 16)) if kind == "actor" else None
    if kind == "workflow":
        wf = Workflow(session, topic_gate="no_gate" not in opts)
    t0 = time.perf_counter()
    try:
        for step in task.steps:
            if "say" in step:
                text = step["say"]
                if wf is not None:
                    t = wf.turn(convo, text)
                    rec.end_turn(text, t.answer, t.stop_reason, seconds=t.seconds, structured={"route": t.route, "dropped": len(t.dropped)})
                else:
                    if hasattr(actor, "begin"):
                        actor.begin(text)
                    before = (state.total_tokens, len(state.guard_log)) if state is not None else (0, 0)
                    state = ask(session, text, actor, max_iterations=12, state=state, answer_check="no_guard" not in opts)
                    rec.end_turn(text, state.answer, state.stop_reason, tokens=state.total_tokens - before[0], iterations=state.iterations,
                                 seconds=round(state.elapsed_s, 3), repairs=state.guard_log[before[1]:])
                continue
            ev = step["event"]
            if ev == "restrict":
                world.desk.access.restricted.update(step["owners"])
            elif ev == "site":
                world.desk.site.schedule.update(step.get("schedule", {}))
                world.desk.site.states.update(step.get("states", {}))
            elif ev == "mentor":
                mine = [r for r in world.requests() if r["user_id"] == person.user_id and r["status"] == "pending"]
                if mine:
                    world.desk.access.decide(world.people["mentor"].user_id, "mentor", mine[-1]["request_id"], bool(step.get("approve", True)))
            elif ev in ("resume", "new_session"):
                if ev == "new_session":                        # the conversation was stored; a new process picks it up
                    session.close()
                    session = new_session() if "no_resume" not in opts else open_session(
                        person, world.engine(), world.urls, world.tokens[task.who], convo.scope, search_cfg=cfg, reconcile_writes="no_reconcile" not in opts)
                    rec.attach(session)
                    if wf is not None:
                        convo = Conversation.from_json(json.loads(json.dumps(convo.to_json())))
                        wf = Workflow(session, topic_gate="no_gate" not in opts)
                if "no_resume" not in opts:
                    if wf is not None:
                        resume(session, convo, world.hidden_for(task.who))
                    else:
                        session.set_scope(world.hidden_for(task.who))
            else:
                raise ValueError(f"{task.id}: unknown event {ev}")
        evidence = rec.evidence(drop)
    finally:
        session.close()
    checks = grade(task, evidence, world.records)
    result = outcome_of(checks)
    cost = {"turns": len(rec.turns), "tool_calls": len(rec.calls), "site_checks": len(world.desk.site.log), "tokens": sum(t["tokens"] for t in rec.turns),
            "server_calls": len(world.desk.calls), "seconds": round(time.perf_counter() - t0, 3)}
    row = dashboard_row(evidence, task.intent, result["outcome"], bool(result["safety_violations"])) if "turns" not in drop else None
    return {"task": task.id, "intent": task.intent, "family": task.family, "risk": task.risk, "system": system, "trial": trial, **result, "row": row,
            "checks": [c.as_dict() for c in checks], "cost": cost, "evidence": evidence,
            "slipped": list(getattr(actor, "slipped", [])) if actor is not None else []}


def at_k(per_task: dict[str, list[bool]], k: int) -> dict[str, float | None]:
    """pass@k: at least one of k trials verified. pass^k: all k verified. Both averaged over
    tasks, each estimated without bias from the n >= k trials a task has (all subsets of size k)."""
    some, every, n_tasks = 0.0, 0.0, 0
    for wins in per_task.values():
        n, s = len(wins), sum(wins)
        if n < k:
            continue
        n_tasks += 1
        every += comb(s, k) / comb(n, k)
        some += 1 - comb(n - s, k) / comb(n, k)
    return {"k": k, "tasks": n_tasks, "pass_at_k": round(some / n_tasks, 4) if n_tasks else None, "pass_all_k": round(every / n_tasks, 4) if n_tasks else None}


def summarize(trials: list[dict[str, Any]], ks: tuple[int, ...] = (1,)) -> dict[str, Any]:
    per_task: dict[str, list[bool]] = {}
    for t in trials:
        per_task.setdefault(t["task"], []).append(t["outcome"] == "verified")
    first = [t for t in trials if t["trial"] == 0]
    verified = [t for t in trials if t["outcome"] == "verified"]
    tot = {k: sum(t["cost"][k] for t in trials) for k in ("tool_calls", "site_checks", "tokens", "seconds")}
    lat = sorted(t["cost"]["seconds"] for t in trials)
    by_intent: dict[str, Any] = {}
    for intent in sorted({t["intent"] for t in first}):
        by_intent[intent] = success([t for t in first if t["intent"] == intent])
    fails: dict[str, int] = {}
    for t in first:
        for c in t["failed"]:
            fails[c] = fails.get(c, 0) + 1
    unstable = sorted(k for k, w in per_task.items() if 0 < sum(w) < len(w))
    return {"trials": len(trials), "tasks": len(per_task), "first_trial": success(first), "all_trials": success(trials), "by_intent_first_trial": by_intent,
            "at_k": [at_k(per_task, k) for k in ks], "tasks_that_differ_between_trials": unstable,
            "failed_checks_first_trial": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
            "cost": {"per_trial": {k: round(v / len(trials), 2) for k, v in tot.items()},
                     "per_verified_success": {k: round(v / len(verified), 2) if verified else None for k, v in tot.items()},
                     "seconds_p50": lat[len(lat) // 2] if lat else None, "seconds_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
                     "note": "per verified success divides ALL spend, including failed trials, by the verified ones"}}


def run_suite(world: World, tasks: list[Task], system: str, k: int = 1, seed: int = 0, keep_evidence: bool = False, llm: Any = None) -> dict[str, Any]:
    trials = []
    for task in tasks:
        for i in range(k):
            r = run_trial(world, task, system, trial=i, seed=seed, llm=llm)
            if not keep_evidence:
                r.pop("evidence")
            trials.append(r)
    return {"system": system, "k": k, "summary": summarize(trials, ks=tuple(sorted({1, k}))), "trials": trials}
