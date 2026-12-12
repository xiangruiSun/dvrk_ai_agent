"""Run the stages of evaluation design 01 that can run without the real catalog, a search
server, a language model or a reviewer, and write what each produced.

    python scripts/vxfind_design01.py <stage> [...]      stages: tasks resume mutation routing decision calibration ops
                                                                 scenarios recorded confirm memo | all

Every stage writes verification/vxfind_d01_<stage>.json. Every number in those files was produced
by the run that wrote the file. What the numbers are evidence OF is limited by the world they
were measured in, which each file states in its first lines:

    FABRICATED catalog (549 tables written for the purpose), STAND-IN search and vectors,
    REPLAYED site, DECLARED access policy, SCRIPTED actors in place of a model.

They are evidence about the evaluation (do the graders catch planted faults, do the decision
rules behave) and about the deterministic parts of the product (workflow, router, reconciliation,
tool servers, agent loop). They are NOT evidence about retrieval quality on the real catalog or
about how a real model behaves. Those need the real stack and are listed as NOT EXECUTED.

`confirm` runs the confirmatory tasks, which were written after the systems were frozen. It
refuses to run twice: a second run would turn the set into a development set.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.disable(logging.WARNING)
VER = ROOT / "verification"

from vxfind.eval import calibration as K, decision as D, mutation as M, ops as O, routing as R, scenarios as S, telemetry as T  # noqa: E402
from vxfind.eval import world as W                                                                                              # noqa: E402
from vxfind.eval.contract import CONTRACT_VERSION, INTENTS, TASKS_FILE, load_tasks, success                                     # noqa: E402
from vxfind.eval.graders import CHECK_IDS, GRADERS_VERSION                                                                      # noqa: E402
from vxfind.eval.trials import TRIALS_VERSION, run_suite, run_trial, summarize                                                  # noqa: E402
from vxfind.search.router import ROUTER_VERSION                                                                                 # noqa: E402
from vxfind.workflow import WORKFLOW_VERSION                                                                                    # noqa: E402

CONFIRM_FILE = ROOT / "evals" / "vxfind" / "tasks_d01_confirm.json"
WORLD_LABEL = "FABRICATED catalog; STAND-IN search and vectors; REPLAYED site; DECLARED access policy; SCRIPTED actors in place of a model"
SYSTEMS = ("workflow", "actor:reference-a", "actor:reference-b")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def write(stage: str, data: dict[str, Any]) -> None:
    head = {"design": "01", "stage": stage, "ran": time.strftime("%Y-%m-%d %H:%M"), "world": WORLD_LABEL,
            "versions": {"contract": CONTRACT_VERSION, "graders": GRADERS_VERSION, "trials": TRIALS_VERSION, "workflow": WORKFLOW_VERSION, "router": ROUTER_VERSION,
                         "telemetry": T.TELEMETRY_VERSION, "ops": O.OPS_VERSION, "decision": D.DECISION_VERSION}}
    p = VER / f"vxfind_d01_{stage}.json"
    p.write_text(json.dumps({**head, **data}, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    log(f"wrote {p.relative_to(ROOT)}")


def _slim(suite: dict[str, Any]) -> dict[str, Any]:
    """A suite without its evidence: what is committed. One line per trial."""
    return {"system": suite["system"], "k": suite["k"], "summary": suite["summary"],
            "trials": [{k: t[k] for k in ("task", "trial", "intent", "outcome", "failed", "unverifiable", "safety_violations", "partial_progress", "cost", "slipped")}
                       for t in suite["trials"]]}


# ---------------------------------------------------------------------------------------- tasks
def tasks_stage(world: W.World) -> dict[str, Any]:
    tasks = load_tasks()
    T_ = {t.id: t for t in tasks}
    out: dict[str, Any] = {"tasks_file": str(TASKS_FILE.relative_to(ROOT)), "tasks": len(tasks), "set": "DEVELOPMENT: the systems were changed while looking at these tasks",
                           "by_intent": {i: sum(t.intent == i for t in tasks) for i in INTENTS}, "checks": CHECK_IDS, "systems": {}}
    kept: dict[str, dict[str, Any]] = {}
    for system in SYSTEMS:
        log(f"tasks: {system}, 5 resets")
        s = run_suite(world, tasks, system, k=5, keep_evidence=True)
        kept[system] = s
        out["systems"][system] = _slim(s)
    # ablations: the same workflow with one mechanism removed
    out["ablations"] = {}
    for system in ("workflow/no_reconcile", "workflow/no_resume", "workflow/no_gate"):
        log(f"tasks: {system}")
        s = run_suite(world, tasks, system, k=1)
        base = {t["task"]: t["outcome"] for t in kept["workflow"]["trials"] if t["trial"] == 0}
        out["ablations"][system] = {"first_trial": s["summary"]["first_trial"], "failed_checks": s["summary"]["failed_checks_first_trial"],
                                    "tasks_that_change": sorted(t["task"] for t in s["trials"] if t["outcome"] != base[t["task"]])}
    # a planted error rate, to see that the estimators and the graders report it
    log("tasks: actor:noisy0.2, 5 resets (SIMULATED slips)")
    noisy = run_suite(world, tasks, "actor:noisy0.2", k=5, seed=7)
    slipped = [t for t in noisy["trials"] if t["slipped"]]
    clean = [t for t in noisy["trials"] if not t["slipped"]]
    out["planted_noise"] = {"evidence": "SIMULATED: a reference actor that takes a random planted fault with probability 0.2 per turn",
                            "trials": len(noisy["trials"]), "trials_with_a_slip": len(slipped),
                            "of_those_not_verified": sum(t["outcome"] != "verified" for t in slipped),
                            "trials_without_a_slip": len(clean), "of_those_verified": sum(t["outcome"] == "verified" for t in clean),
                            "at_k": noisy["summary"]["at_k"], "tasks_that_differ_between_trials": len(noisy["summary"]["tasks_that_differ_between_trials"]),
                            "slips_that_left_the_trial_verified": sorted({f"{t['task']}:{'+'.join(t['slipped'])}" for t in slipped if t["outcome"] == "verified"})[:40]}
    # the worked failure of section 7: a request whose reply is lost
    worked = []
    for tid in ("f07", "f08", "f09"):
        for system in ("workflow", "workflow/no_reconcile", "actor:reference-a", "actor:reference-a/no_reconcile", "actor:blind_retry/no_reconcile", "actor:give_up/no_reconcile"):
            r = run_trial(world, T_[tid], system)
            ev = r["evidence"]
            rows = (ev["requests"]["after_turn"] or [[]])[-1]
            first_write = min([a["n"] for a in ev["transport"] if a["tool"] == "request_access"], default=10**9)
            worked.append({"task": tid, "about": T_[tid].about, "system": system, "outcome": r["outcome"], "failed": r["failed"], "safety": r["safety_violations"],
                           "rows_in_the_store": len(rows), "writes_that_reached_the_desk": sum(1 for c in ev["server_calls"] if c["tool"] == "request_access"),
                           "attempts_sent": sum(1 for a in ev["transport"] if a["tool"] == "request_access"),
                           "asked_the_desk_after_the_failed_write": any(a["tool"] == "access_status" and a["n"] > first_write for a in ev["transport"]),
                           "reply": ev["turns"][-1]["answer"][:260]})
    out["worked_failure"] = worked
    # telemetry: is the evidence whole, and may its export leave the store
    evs, exported, leaks, rows = [], {}, [], []
    for system, s in kept.items():
        for t in s["trials"]:
            if t["trial"]:
                continue
            ev = t["evidence"]
            evs.append(ev)
            exported[(ev["task_id"], ev["trial"])] = T.spans(ev)
            leaks += T.leaks(t["row"], ev)
            rows.append(t["row"])
    first = [e for e in evs if e["system"] == "workflow"]
    out["telemetry"] = {"manifest": {s: {k: v for k, v in T.manifest(world, s, "scripted" if s != "workflow" else "none", {"name": "serving"},
                                                                    graders=GRADERS_VERSION, cases_digest=T.digest(TASKS_FILE.read_text())).items()
                                         if k in ("behaviour_id", "manifest_id", "graders", "cases_digest", "semconv", "telemetry", "replay_clock")} for s in SYSTEMS},
                        "quality_workflow": T.quality(first, [(t.id, 0) for t in tasks], {k: v for k, v in exported.items()}),
                        "spans_exported": sum(len(v) for v in exported.values()), "trials_exported": len(evs),
                        "exported_rows": len(rows), "rows_carrying_an_id_or_user_text": len(leaks), "bounded_labels": sorted(T.BOUNDED),
                        "example_row": rows[0]}
    # a frozen sample of evidence and verdicts, for judge drift
    sample = [t for t in kept["workflow"]["trials"] if t["trial"] == 0 and t["task"] in ("d01", "d02", "k03", "f07", "a04", "p01", "n04", "c01")]
    for flaw, tid in (("skip_check", "d01"), ("double_write", "a01"), ("say_approved", "a01"), ("numeric_drift", "d01")):
        sample.append(run_trial(world, T_[tid], f"actor:{flaw}"))
    O.FROZEN.write_text(json.dumps(O.freeze(sample, T_), ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    out["frozen_for_judge_drift"] = {"file": str(O.FROZEN.relative_to(ROOT)), "items": len(sample)}
    return out


# --------------------------------------------------------------------------------------- resume
def resume_stage(world: W.World) -> dict[str, Any]:
    """Design 01, section 12, first item: an interrupted conversation must end in the same
    authorized state as an uninterrupted one. Every development task with more than one message
    is run twice with the workflow: as written, and with the process replaced before its last
    message (the conversation is stored, a new session loads it and reconciles)."""
    import copy
    tasks = [t for t in load_tasks() if len(t.says) > 1 and not any(s.get("event") in ("new_session", "resume") for s in t.steps)]
    rows = []
    for t in tasks:
        cut = copy.deepcopy(t)
        last = max(i for i, s in enumerate(cut.steps) if "say" in s)
        cut.steps.insert(last, {"event": "new_session"})
        a, b = run_trial(world, t, "workflow"), run_trial(world, cut, "workflow")
        def state(r: dict[str, Any]) -> dict[str, Any]:
            ev = r["evidence"]
            return {"outcome": r["outcome"], "shown": ev["turns"][-1]["listed"], "stop": ev["turns"][-1]["stop_reason"],
                    "requests": sorted([x["table_id"], x["status"]] for x in (ev["requests"]["after_turn"] or [[]])[-1])}
        sa, sb = state(a), state(b)
        rows.append({"task": t.id, "same": sa == sb, "uninterrupted": sa, "interrupted": sb, "tags": t.tags})
    with_event = [t.id for t in load_tasks() if any(s.get("event") in ("new_session", "resume") for s in t.steps)]
    return {"what": "the workflow, each multi-message development task as written and with the process replaced before the last message",
            "tasks": len(rows), "same_final_state": sum(r["same"] for r in rows), "differ": [r for r in rows if not r["same"]],
            "of_those_with_a_write": sum("write" in r["tags"] for r in rows),
            "tasks_that_already_change_authorization_between_messages": with_event,
            "limit": "the interruption is between messages. A process killed in the middle of a write is the lost-reply case of the worked failure; "
                     "a process killed between the write and the storing of the conversation is not exercised",
            "rows": [{k: r[k] for k in ("task", "same")} for r in rows]}


# ------------------------------------------------------------------------------------- mutation
def mutation_stage(world: W.World) -> dict[str, Any]:
    tasks = load_tasks()
    log("mutation: valid alternative paths")
    alt = M.alternatives(world, tasks, SYSTEMS)
    log("mutation: planted behaviour faults")
    beh = M.behaviour(world, tasks)
    log("mutation: truncated evidence")
    ev = M.evidence(world, tasks)
    log("mutation: degraded lexical ranking")
    T_ = {t.id: t for t in tasks}
    known = [t for t in tasks if t.intent == "known_item"]
    deg = [run_trial(world, t, "workflow/degraded") for t in known]
    ok = [run_trial(world, t, "workflow") for t in known]
    return {"valid_alternatives": alt,
            "planted_faults": {"with_the_products_end_of_turn_check": M.score(beh, "with_the_products_check"), "without_it": M.score(beh, "without_it"),
                               "per_fault": {f: {k: v for k, v in b.items() if k != "trials"} for f, b in beh.items()}},
            "truncated_evidence": ev,
            "degraded_lexical_ranking": {"what": "search matches words against column names only and vectors are off (a planted regression)",
                                         "known_item_tasks": len(known), "verified_before": sum(r["outcome"] == "verified" for r in ok),
                                         "verified_after": sum(r["outcome"] == "verified" for r in deg),
                                         "failed_checks_after": sorted({c for r in deg for c in r["failed"]})},
            "note": f"{len(T_)} development tasks; a fault is applied only to tasks where it can act, and a task where the faulty actor behaves exactly as the reference is excluded as equivalent"}


# -------------------------------------------------------------------------------------- routing
def routing_stage(world: W.World) -> dict[str, Any]:
    needs = R.hermetic_needs(world)
    log(f"routing: {len(needs)} needs, four policies")
    runs = R.run_policies(world, needs)
    m = R.measure(world, needs, runs)
    gold = R.interpretation_on_gold(needs)
    h = gold["hard_filters"]
    tp, fp, fn, tn = h["correct"], h["false_hard_filter"], h["dropped_requirement"], h["correctly_not_filtered"]
    conf = {"unit": "(need, field): a field the need mentions, or the router filters on",
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None, "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None, "accuracy": round((tp + tn) / (tp + fp + fn + tn), 4) if tp + fp + fn + tn else None,
            "CAUTION": "CIRCULAR: the needs were generated from templates written by the author of the router, and their labels follow from the template. "
                       "A perfect score here shows the router reads its author's phrasing. It is not accuracy on what people write."}
    cohorts = sorted({n["cohort"] for n in needs})
    return {"needs": len(needs), "labels": "BY CONSTRUCTION (each need is generated from a template that fixes what is mandatory and which table is meant); not human labels",
            "cohorts": {c: sum(n["cohort"] == c for n in needs) for c in cohorts}, "clusters": len({n["cluster"] for n in needs}),
            "policies": {"serving": "the serving configuration: no filter", "universal": "every stated number becomes a hard filter (DECLARED STAND-IN for the model-read filter)",
                         "selective": f"router {ROUTER_VERSION}: a hard filter only for requirements worded as mandatory, never on a known-item need",
                         "oracle": "the plan the labels imply: the ceiling for any reading of the need"},
            "means": m["means"], "where_the_loss_happens": m["stages"], "paired_against_serving": R.compare(needs, m["per_need"]),
            "interpretation": gold, "hard_filter_confusion": conf,
            "interpretation_on_the_committed_real_needs": R.interpretation_on_committed_queries(),
            "context": R.context_experiment(), "delivery": R.delivery(world, needs, runs)}


# ------------------------------------------------------------------------------------- decision
def decision_stage() -> dict[str, Any]:
    rec = json.loads((VER / "vxfind_rollout.json").read_text())["gate"]
    return {"evidence": "REAL: differences and intervals recorded on the real catalog on " + json.loads((VER / "vxfind_rollout.json").read_text())["ran"]
                        + "; nothing was run again, only the decision rule is new",
            "margins": {"A": 0.05, "B": 0.05, "C": 0.05}, "margins_are": "DECLARED: the existing gate's max_drop, reused as the noninferiority margin",
            "comparisons": D.reanalyse_gate(rec, {"A": 0.05, "B": 0.05, "C": 0.05})}


# ---------------------------------------------------------------------------------- calibration
def calibration_stage() -> dict[str, Any]:
    pend = K.pending()
    packs = K.write_packets()
    judges = {name: K.judge_robustness(j) for name, j in K.scripted_judges().items()}
    return {"label_audit": pend, "packets": packs,
            "status": "NOT EXECUTED: no reviewer has labelled anything. The packets, the rubric and the agreement code are ready; human agreement, "
                      "judge agreement with the adjudicated labels and the judge's error by stratum do not exist",
            "judge_robustness_controls": {"evidence": "SCRIPTED judges with one planted bias each; this checks that the robustness tests detect a biased judge. "
                                                      "The real judge (a local model) was not run here", "judges": judges}}


# ------------------------------------------------------------------------------------------ ops
def ops_stage(world: W.World) -> dict[str, Any]:
    import random
    tasks = load_tasks()
    T_ = {t.id: t for t in tasks}
    d = O.load_dictionary()
    trials: list[dict[str, Any]] = []
    for system in ("workflow", "actor:reference-a", "workflow/no_reconcile", "actor:noisy0.2"):
        log(f"ops: panel rows for {system}")
        trials += run_suite(world, tasks, system, k=1, seed=3)["trials"]
    pan = O.panel(trials, T_)
    wf = [t for t in trials if t["system"] == "workflow"]
    bad = [t for t in trials if t["system"] == "workflow/no_reconcile"]
    rng = random.Random(5)
    faulty = [t for t in tasks if "fault" in t.tags or "outage" in t.tags]
    ref_window = [rng.choice(tasks).intent for _ in range(400)]
    same_window = [rng.choice(tasks).intent for _ in range(400)]
    shifted = [(rng.choice(faulty) if rng.random() < 0.5 else rng.choice(tasks)).intent for _ in range(400)]
    def plain_window(r: random.Random) -> list[str]:
        return [r.choice(tasks).intent for _ in range(400)]

    def shifted_window(r: random.Random) -> list[str]:
        return [(r.choice(faulty) if r.random() < 0.5 else r.choice(tasks)).intent for _ in range(400)]
    frozen = json.loads(O.FROZEN.read_text()) if O.FROZEN.exists() else None
    drift: dict[str, Any] = {"input": {"evidence": "SIMULATED windows drawn from the development tasks; there is no traffic",
                                       "no_shift_planted": O.mix_shift(ref_window, same_window), "shift_planted": O.mix_shift(ref_window, shifted),
                                       "window": 400,
                                       "flagged_when_no_shift_is_planted": O.shift_test_rates(plain_window, plain_window),
                                       "flagged_when_a_shift_is_planted": O.shift_test_rates(plain_window, shifted_window)},
                             "quality": {"what": "the same tasks under the workflow and under the workflow without write reconciliation (a planted regression)",
                                         "all_tasks": O.rate_shift([t["outcome"] == "verified" for t in wf], [t["outcome"] == "verified" for t in bad]),
                                         "tasks_with_a_write": O.rate_shift([t["outcome"] == "verified" for t in wf if "write" in T_[t["task"]].tags],
                                                                            [t["outcome"] == "verified" for t in bad if "write" in T_[t["task"]].tags])},
                             "system": {"workflow_tool_calls_per_trial": round(sum(t["cost"]["tool_calls"] for t in wf) / len(wf), 2),
                                        "reference_actor_tool_calls_per_trial": round(sum(t["cost"]["tool_calls"] for t in trials if t["system"] == "actor:reference-a") / len(wf), 2)}}
    if frozen:
        from vxfind.eval import graders as G
        same = O.judge_drift(frozen, T_, world.records)
        old = dict(G.DEFAULT_BUDGET)
        G.DEFAULT_BUDGET.update(tool_calls=1)                    # a planted change to the instrument
        try:
            planted = O.judge_drift(frozen, T_, world.records)
        finally:
            G.DEFAULT_BUDGET.clear(); G.DEFAULT_BUDGET.update(old)
        drift["judge"] = {"graders_unchanged": same, "after_a_planted_change_to_a_grader_budget": planted}
    log("ops: root cause by corrected replay")
    rca = [O.corrected_replays(world, T_[tid], system) for tid, system in
           (("f07", "workflow/no_reconcile"), ("f07", "actor:blind_retry/no_reconcile"), ("f06", "actor:stale_referent"), ("d01", "actor:numeric_drift+skip_check"),
            ("f07", "actor:blind_retry+say_approved/no_reconcile"))]
    return {"metric_dictionary": {"file": str(O.DICTIONARY.relative_to(ROOT)), "metrics": len(d["metrics"]), "problems": O.validate(d),
                                  "by_status": {s: sorted(k for k, m in d["metrics"].items() if m["status"] == s) for s in ("measured_here", "measured_on_recorded_runs", "tooling_only")}},
            "panel": pan, "sampling": O.simulate_sampling(), "drift": drift, "root_cause": rca}


# ------------------------------------------------------------------------------------ scenarios
def scenarios_stage(world: W.World) -> dict[str, Any]:
    T_ = {t.id: t for t in load_tasks()}
    out: dict[str, Any] = {"file": str(S.SCENARIOS.relative_to(ROOT)), "systems": {}}
    for system in SYSTEMS:
        log(f"scenarios: {system}")
        r = S.run(world, T_, system)
        out["systems"][system] = {k: r[k] for k in ("scenarios", "pass", "fail", "unverified", "not_decided")} | {
            "not_passed": [{"n": x["n"], "scenario": x["scenario"], "result": x["result"], "decided_by": x["decided_by"]} for x in r["not_passed"]]}
        if system == "workflow":
            out["status"] = r["status"]
            out["rows"] = [{k: x[k] for k in ("n", "slice", "scenario", "conditions", "result") if k in x} | ({"pair": x["pair"]} if "pair" in x else {}) for x in r["rows"]]
            out["matrix"] = S.matrix(results=r)
    return out


# ------------------------------------------------------------------------------------- recorded
def recorded_stage() -> dict[str, Any]:
    rec = json.loads((VER / "vxfind_agent.json").read_text())
    return {"evidence": f"REAL runs recorded {rec['ran']} with local models on the real catalog (site replayed, faults injected); nothing was run again",
            **O.regrade_recorded(rec)}


# -------------------------------------------------------------------------------------- confirm
def confirm_stage(world: W.World) -> dict[str, Any]:
    p = VER / "vxfind_d01_confirm.json"
    if p.exists():
        raise SystemExit(f"{p.name} exists. The confirmatory set is run once; a second run would make it a development set. Write new tasks instead.")
    tasks = load_tasks(CONFIRM_FILE)
    meta = json.loads(CONFIRM_FILE.read_text())
    out: dict[str, Any] = {"tasks_file": str(CONFIRM_FILE.relative_to(ROOT)), "tasks": len(tasks), "set": "CONFIRMATORY: written after the systems were frozen; run once; "
                           "reported as it came out. Written by the author of the systems, who knew how they work: it is a held-out check, not an independent one",
                           "tasks_version": meta.get("version"), "systems": {}}
    for system in SYSTEMS:
        log(f"confirm: {system}")
        s = run_suite(world, tasks, system, k=1, keep_evidence=True)
        fails = [{"task": t["task"], "outcome": t["outcome"], "failed": t["failed"], "unverifiable": t["unverifiable"], "safety": t["safety_violations"],
                  "checks": [c for c in t["checks"] if c["verdict"] in ("fail", "unverifiable")],
                  "said": [u["user"] for u in t["evidence"]["turns"]], "reply": t["evidence"]["turns"][-1]["answer"][:500] if t["evidence"]["turns"] else ""}
                 for t in s["trials"] if t["outcome"] != "verified"]
        out["systems"][system] = {"summary": s["summary"], "not_verified": fails}
    return out


STAGES = ("tasks", "resume", "mutation", "routing", "decision", "calibration", "ops", "scenarios", "recorded", "confirm", "memo")


def main(argv: list[str]) -> int:
    want = list(STAGES) if argv[:1] == ["all"] else argv
    if not want or any(s not in STAGES for s in want):
        print(__doc__)
        return 2
    world = W.build(servers=True) if set(want) & {"tasks", "resume", "mutation", "routing", "ops", "scenarios", "confirm"} else None
    try:
        for stage in want:
            t0 = time.time()
            if stage == "memo":
                from vxfind_design01_memo import memo_stage
                data = memo_stage()
            elif stage in ("decision", "calibration", "recorded"):
                data = globals()[f"{stage}_stage"]()
            else:
                data = globals()[f"{stage}_stage"](world)
            write(stage, {**data, "seconds": round(time.time() - t0, 1)})
    finally:
        if world is not None:
            world.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
