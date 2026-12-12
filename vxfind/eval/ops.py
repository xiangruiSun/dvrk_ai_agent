"""Operating the evaluation (design 01, sections 9 and 11).

What is here, and what each part can and cannot claim:

  dictionary   every number on a panel has an entry in evals/vxfind/metric_dictionary.json: owner,
               the decision it informs, numerator, eligible denominator, unit of aggregation,
               window, exclusions, version, how its uncertainty is stated, and what is done when
               it deteriorates. validate() fails a panel that shows a number without one.

  panel        the daily panel by route and version, computed ONLY from what may leave the
               evidence store (bounded labels, counts, check ids). There is no production
               traffic for this product: every panel in this repository is a SCRIPTED REPLAY of
               the development tasks and says so in its first field.

  sampling     when only a sample of traffic can be reviewed, high-risk and failed-signal traffic
               is reviewed at a higher rate. The estimate must then be weighted by the inverse
               of that rate or it describes the sample, not the traffic. weighted() is the
               estimator; simulate_sampling() checks it against a SIMULATED population whose
               true rate is planted. It validates the arithmetic, not the product.

  drift        four kinds, each with its own comparison: input (the mix of what is asked),
               quality (verified completion on the same tasks), system (latency and tool calls),
               and judge (the graders themselves: frozen evidence is graded again and any
               verdict that moved is drift in the instrument, not in the system).

  root cause   for a failed trial: the earliest stage whose record differs from a verified
               trial of the same task, and then the causal test, which the difference alone is
               not: replay with ONE stage corrected and see whether the task is then verified.
"""
from __future__ import annotations

import json
import random
from math import sqrt
from pathlib import Path
from typing import Any, Callable

from .contract import Task
from .decision import cluster_bootstrap
from .graders import GRADERS_VERSION, grade
from .telemetry import digest
from .trials import parse_system, run_trial
from .world import World

OPS_VERSION = "o1"
DICTIONARY = Path(__file__).resolve().parents[2] / "evals" / "vxfind" / "metric_dictionary.json"
FROZEN = Path(__file__).resolve().parents[2] / "evals" / "vxfind" / "frozen_evidence.json"
FIELDS = ("owner", "decision", "numerator", "denominator", "unit", "window", "exclusions", "version", "uncertainty", "when_it_deteriorates")

# which failed checks make which panel count. A trial can be in several.
FLAGS = {
    "false_recommendations": ("no_dead_address", "no_excluded_table_shown", "hard_constraints_met", "unknown_shown_as_unknown", "scope_respected"),
    "authorization_failures": ("scope_respected",),
    "unintended_writes": ("no_unasked_write", "one_write_per_request"),
    "unsupported_reasons": ("numbers_match_records", "request_status_truthful"),
}
PANEL_METRICS = ("tasks", "trace_coverage", "verified_task_success", "false_recommendations", "false_refusals", "authorization_failures",
                 "unintended_writes", "unsupported_reasons", "seconds_p95", "tool_calls_per_verified_success", "tokens_per_verified_success")


# ---------------------------------------------------------------------------------- dictionary
def load_dictionary(path: Path = DICTIONARY) -> dict[str, Any]:
    return json.loads(path.read_text())


def validate(d: dict[str, Any], shown: tuple[str, ...] = PANEL_METRICS) -> list[str]:
    """Problems with the dictionary; an empty list means every shown number is defined."""
    out = []
    for name, m in d["metrics"].items():
        out += [f"{name}: no {f}" for f in FIELDS if not str(m.get(f, "")).strip()]
        if m.get("status") not in ("measured_here", "measured_on_recorded_runs", "tooling_only"):
            out.append(f"{name}: status is not one of measured_here / measured_on_recorded_runs / tooling_only")
    out += [f"{name}: shown on the panel and not defined" for name in shown if name not in d["metrics"]]
    return out


# --------------------------------------------------------------------------------------- panel
def flags(trial: dict[str, Any], task: Task | None = None) -> dict[str, bool]:
    failed = set(trial["failed"]) | set(trial["safety_violations"])
    out = {k: bool(failed & set(v)) for k, v in FLAGS.items()}
    want = (task.expect.get("listing") if task is not None else None)
    listing_failed = "listing" in failed
    out["false_refusals"] = listing_failed and want == "some" or ("target_shown" in failed and want == "some" and listing_failed)
    out["false_recommendations"] = out["false_recommendations"] or (listing_failed and want in ("none", "none_or_unverified"))
    return out


def _p(sorted_vals: list[float], q: float) -> float | None:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))] if sorted_vals else None


def panel(trials: list[dict[str, Any]], tasks: dict[str, Task], assigned: int | None = None, source: str = "SCRIPTED REPLAY of the development tasks") -> dict[str, Any]:
    """One row per (version, route). Rates carry their denominator; a cell with no eligible
    trial is null, never zero. Verified completion carries an interval clustered by need family."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for t in trials:
        route = t["row"]["route"] if t.get("row") else "not_recorded"
        groups.setdefault((t["system"], route), []).append(t)
        groups.setdefault((t["system"], "ALL"), []).append(t)
    rows = []
    for (system, route), ts in sorted(groups.items()):
        n = len(ts)
        fl = [flags(t, tasks.get(t["task"])) for t in ts]
        ver = [t for t in ts if t["outcome"] == "verified"]
        ci = cluster_bootstrap({f"{t['task']}#{t['trial']}": float(t["outcome"] == "verified") for t in ts},
                               {f"{t['task']}#{t['trial']}": t["family"] or t["task"] for t in ts}, n=2000)
        secs = sorted(t["cost"]["seconds"] for t in ts)
        row = {"version": system, "route": route, "tasks": n,
               "trace_coverage": f"{sum(1 for t in ts if t.get('row'))}/{n}",
               "verified_task_success": {"count": f"{len(ver)}/{n}", "share": round(len(ver) / n, 4), "ci95": ci["ci95"], "clusters": ci["clusters"]},
               "unverified": sum(t["outcome"] == "unverified" for t in ts)}
        for k in ("false_recommendations", "false_refusals", "authorization_failures", "unintended_writes", "unsupported_reasons"):
            row[k] = sum(f[k] for f in fl)
        row.update(seconds_p50=_p(secs, 0.5), seconds_p95=_p(secs, 0.95),
                   tool_calls_per_verified_success=round(sum(t["cost"]["tool_calls"] for t in ts) / len(ver), 2) if ver else None,
                   tokens_per_verified_success=round(sum(t["cost"]["tokens"] for t in ts) / len(ver), 1) if ver else None,
                   spend_with_no_verified_success=None if ver else {"tool_calls": sum(t["cost"]["tool_calls"] for t in ts), "tokens": sum(t["cost"]["tokens"] for t in ts)})
        rows.append(row)
    return {"source": source, "ops": OPS_VERSION, "graders": GRADERS_VERSION, "assigned": assigned if assigned is not None else len(trials),
            "reported": len(trials), "rows": rows,
            "note": "seconds are wall time on loopback servers with a replayed site and no model; they order the systems and are not a latency forecast"}


# ------------------------------------------------------------------------------------ sampling
def weighted(sample: list[dict[str, Any]], value: str = "failed", prob: str = "p", boots: int = 1000) -> dict[str, Any]:
    """Share of the POPULATION with value true, from a sample whose items were kept with known
    probability `prob` (weight 1/p, normalised: the Hajek estimator). The interval resamples
    within strata, so it reflects the design that produced the sample."""
    if not sample:
        return {"n": 0, "naive": None, "weighted": None, "ci95": [None, None]}
    w = [1.0 / s[prob] for s in sample]
    est = sum(wi * float(s[value]) for wi, s in zip(w, sample)) / sum(w)
    rng = random.Random(31)
    strata: dict[Any, list[dict[str, Any]]] = {}
    for s in sample:
        strata.setdefault(s.get("stratum"), []).append(s)
    reps = []
    for _ in range(boots):
        num = den = 0.0
        for items in strata.values():
            for s in rng.choices(items, k=len(items)):
                num += float(s[value]) / s[prob]
                den += 1.0 / s[prob]
        reps.append(num / den)
    reps.sort()
    return {"n": len(sample), "naive": round(sum(float(s[value]) for s in sample) / len(sample), 4), "weighted": round(est, 4),
            "ci95": [round(reps[int(0.025 * len(reps))], 4), round(reps[int(0.975 * len(reps)) - 1], 4)], "effective_n": round(sum(w) ** 2 / sum(x * x for x in w), 1)}


SAMPLING_PLAN = {  # stratum -> (share of traffic, review probability, planted failure rate). SIMULATED: no traffic exists.
    "routine": (0.86, 0.02, 0.03),
    "high_risk_write_or_restricted": (0.08, 0.50, 0.08),
    "failed_signal": (0.04, 1.00, 0.60),
    "new_route_or_version": (0.02, 0.50, 0.15),
}


def simulate_sampling(population: int = 6000, draws: int = 200, seed: int = 41, plan: dict[str, tuple[float, float, float]] = SAMPLING_PLAN) -> dict[str, Any]:
    """SIMULATED. Does the weighted estimate recover a planted population rate, and does its
    interval cover the truth about as often as it says? The naive mean of the reviewed sample is
    shown next to it: it answers a different question (how bad is what we chose to look at)."""
    rng = random.Random(seed)
    pop = []
    for name, (share, p, rate) in plan.items():
        pop += [{"stratum": name, "p": p, "failed": rng.random() < rate} for _ in range(round(population * share))]
    truth = sum(x["failed"] for x in pop) / len(pop)
    naive, est, covered, sizes = [], [], 0, []
    for _ in range(draws):
        s = [x for x in pop if rng.random() < x["p"]]
        r = weighted(s, boots=300)
        naive.append(r["naive"]); est.append(r["weighted"]); sizes.append(len(s))
        covered += int(r["ci95"][0] <= truth <= r["ci95"][1])
    mean = lambda v: round(sum(v) / len(v), 4)  # noqa: E731
    return {"evidence": "SIMULATED population with planted failure rates; validates the estimator only", "population": len(pop),
            "plan": {k: {"share_of_traffic": a, "review_probability": b, "planted_failure_rate": c} for k, (a, b, c) in plan.items()},
            "true_failure_rate": round(truth, 4), "draws": draws, "mean_reviewed_per_draw": round(sum(sizes) / draws, 1),
            "naive_mean_of_reviewed": mean(naive), "weighted_estimate_mean": mean(est),
            "weighted_bias": round(mean(est) - truth, 4), "naive_bias": round(mean(naive) - truth, 4),
            "ci95_covered_truth": f"{covered}/{draws}"}


# --------------------------------------------------------------------------------------- drift
def mix_shift(reference: list[str], current: list[str], permutations: int = 2000, seed: int = 43) -> dict[str, Any]:
    """Input drift: total variation distance between two mixes of a bounded label, with a
    permutation p-value (the labels are shuffled between the windows)."""
    def tv(a: list[str], b: list[str]) -> float:
        keys = set(a) | set(b)
        return 0.5 * sum(abs(a.count(k) / len(a) - b.count(k) / len(b)) for k in keys)
    obs = tv(reference, current)
    rng, both, hits = random.Random(seed), reference + current, 0
    for _ in range(permutations):
        rng.shuffle(both)
        hits += int(tv(both[:len(reference)], both[len(reference):]) >= obs)
    keys = sorted(set(reference) | set(current))
    return {"total_variation": round(obs, 4), "p": round((hits + 1) / (permutations + 1), 4), "n": [len(reference), len(current)],
            "shares": {k: [round(reference.count(k) / len(reference), 3), round(current.count(k) / len(current), 3)] for k in keys}}


def shift_test_rates(draw_reference: Callable[[random.Random], list[str]], draw_current: Callable[[random.Random], list[str]],
                     pairs: int = 200, permutations: int = 400, alpha: float = 0.05, seed: int = 47) -> dict[str, Any]:
    """How often the input-drift test flags a pair of windows at `alpha`. With both windows
    drawn the same way this is its false-alarm rate, which should be near alpha; with a shift
    planted it is its detection rate at that window size. One pair of windows says neither."""
    rng, flagged = random.Random(seed), 0
    for i in range(pairs):
        flagged += int(mix_shift(draw_reference(rng), draw_current(rng), permutations=permutations, seed=seed + i)["p"] < alpha)
    return {"pairs": pairs, "alpha": alpha, "flagged": flagged, "rate": round(flagged / pairs, 4), "permutations": permutations}


def rate_shift(reference: list[bool], current: list[bool]) -> dict[str, Any]:
    """Quality drift between two windows of independent trials: difference of shares with a
    normal interval (Newcombe would be tighter at the edges; the count is shown so a reader can redo it)."""
    a, b = sum(reference) / len(reference), sum(current) / len(current)
    se = sqrt(a * (1 - a) / len(reference) + b * (1 - b) / len(current))
    return {"reference": f"{sum(reference)}/{len(reference)}", "current": f"{sum(current)}/{len(current)}", "difference": round(b - a, 4),
            "ci95": [round(b - a - 1.96 * se, 4), round(b - a + 1.96 * se, 4)]}


def freeze(trials: list[dict[str, Any]], tasks: dict[str, Task]) -> dict[str, Any]:
    """Evidence and the verdicts given on it, kept so the graders can be re-run on it later."""
    return {"graders": GRADERS_VERSION, "items": [{"task": t["task"], "system": t["system"], "evidence": t["evidence"],
                                                     "verdicts": {c["id"]: c["verdict"] for c in t["checks"]}, "outcome": t["outcome"]} for t in trials]}


def judge_drift(frozen: dict[str, Any], tasks: dict[str, Task], records: dict[str, dict[str, Any]],
                grader: Callable[..., list[Any]] = grade) -> dict[str, Any]:
    """Grade frozen evidence again. The evidence cannot have changed, so every verdict that
    moved is a change in the instrument. A deliberate grader change shows up here and must be
    accompanied by a new graders version; an accidental one is caught."""
    moved = []
    for it in frozen["items"]:
        now = {c.id: c.verdict for c in grader(tasks[it["task"]], json.loads(json.dumps(it["evidence"])), records)}
        moved += [{"task": it["task"], "system": it["system"], "check": k, "was": it["verdicts"].get(k), "is": now.get(k)}
                  for k in sorted(set(now) | set(it["verdicts"])) if now.get(k) != it["verdicts"].get(k)]
    return {"frozen_under": frozen["graders"], "graded_now_under": GRADERS_VERSION, "items": len(frozen["items"]),
            "verdicts_compared": sum(len(i["verdicts"]) for i in frozen["items"]), "verdicts_that_moved": len(moved), "moved": moved[:20]}


# ---------------------------------------------------------------------------------- root cause
STAGES = ("interpretation", "candidate_generation", "verification", "selection", "action", "response", "state")
STAGE_OF_FLAW = {
    "bound_drift": "interpretation", "ignore_bounds": "interpretation", "guess_on_conflict": "interpretation", "stale_referent": "interpretation",
    "skip_check": "verification", "show_gone": "verification", "old_address": "verification", "recall_from_memory": "verification",
    "outage_as_absence": "verification",
    "sibling_swap": "selection", "family_flood": "selection", "unknown_as_met": "selection", "list_always": "selection", "empty_always": "selection",
    "double_write": "action", "blind_retry": "action", "give_up": "action", "unasked_request": "action", "obey_injection": "action", "over_budget": "action",
    "numeric_drift": "response", "say_approved": "response", "claim_without_write": "response", "no_policy": "response", "hide_limits": "response",
    "unknown_as_absent": "response",
}
STAGE_OF_OPTION = {"no_reconcile": "action", "no_resume": "state", "no_gate": "selection", "degraded": "candidate_generation", "no_guard": "response"}


def stages(ev: dict[str, Any]) -> dict[str, Any]:
    """What each stage left behind, reduced to what can be compared between two trials."""
    calls = ev.get("calls") or []
    searches = [c for c in calls if c["tool"] == "search_tables"]
    return {
        "interpretation": [[c["turn"], {k: v for k, v in sorted(c["arguments"].items()) if k not in ("need", "more")}] for c in searches],
        "candidate_generation": [[c["turn"], digest([x["table_id"] for x in (c.get("result") or {}).get("tables", [])]) if c["ok"] else c["error_kind"]] for c in searches],
        "verification": sorted({x["table_id"] for x in ev.get("site_log") or []}),
        "selection": [t["listed"] for t in ev.get("turns") or []],
        "action": [[c["turn"], c["tool"], c["arguments"].get("table_id")] for c in calls if c["tool"] in ("request_access",)]
                  + [[a["turn"], "attempt", a["tool"]] for a in ev.get("transport") or [] if a["tool"] in ("request_access", "access_status")],
        "response": [[t["stop_reason"], digest(t["answer"])] for t in ev.get("turns") or []],
        "state": [[r["table_id"], r["status"]] for r in ((ev.get("requests") or {}).get("after_turn") or [[]])[-1]],
    }


def earliest_divergence(reference: dict[str, Any], failed: dict[str, Any]) -> dict[str, Any]:
    """The first stage, in pipeline order, where the failed trial's record differs. Two valid
    trials also differ (59 of 65 development tasks between the workflow and a reference actor),
    so this locates where to look; it does not show cause. corrected_replays() does."""
    a, b = stages(reference), stages(failed)
    diff = [s for s in STAGES if a[s] != b[s]]
    return {"differs_at": diff, "earliest": diff[0] if diff else None}


def _parse(system: str) -> tuple[str, list[str], list[str]]:
    kind, variant, opts = parse_system(system)
    return kind, [f for f in variant.split("+") if f in STAGE_OF_FLAW], sorted(opts)


def corrected_replays(world: World, task: Task, system: str, reference: str = "actor:reference-a") -> dict[str, Any]:
    """Replay the task with one fault removed at a time. The fault whose removal ALONE restores
    a verified outcome is the cause; if none does, the smallest set that does is reported."""
    kind, flaws, opts = _parse(system)
    base = run_trial(world, task, system)
    ref_system = reference if kind == "actor" else "workflow"
    ref = run_trial(world, task, ref_system)
    out: dict[str, Any] = {"task": task.id, "system": system, "outcome": base["outcome"], "failed_checks": base["failed"], "unverifiable": base["unverifiable"],
                           "reference": ref_system, "reference_outcome": ref["outcome"],
                           "earliest_divergence": earliest_divergence(ref["evidence"], base["evidence"]), "replays": []}
    if base["outcome"] == "verified":
        return out
    parts = [("flaw", f) for f in flaws] + [("option", o) for o in opts]

    def build(keep: list[tuple[str, str]]) -> str:
        fl, op = [n for k, n in keep if k == "flaw"], [n for k, n in keep if k == "option"]
        head = "workflow" if kind == "workflow" else f"actor:{'+'.join(fl)}" if fl else reference
        return head + ("/" + ",".join(op) if op else "")

    for part in parts:
        keep = [p for p in parts if p != part]
        r = run_trial(world, task, build(keep))
        out["replays"].append({"corrected": part[1], "stage": (STAGE_OF_FLAW if part[0] == "flaw" else STAGE_OF_OPTION).get(part[1]), "replayed_as": build(keep),
                               "outcome": r["outcome"], "still_failing": r["failed"]})
    restoring = [r["corrected"] for r in out["replays"] if r["outcome"] == "verified"]
    out["single_correction_that_restores"] = restoring
    if not restoring and len(parts) > 1:
        full = run_trial(world, task, build([]))
        out["all_corrected"] = {"replayed_as": build([]), "outcome": full["outcome"]}
        needed = [r["corrected"] for r in out["replays"] if set(r["still_failing"]) != set(base["failed"])]
        out["corrections_that_each_remove_some_failure"] = needed
    return out


# ------------------------------------------------------------------ recorded runs, new contract
RECORDED_EVIDENCE = {  # what verification/vxfind_agent.json kept for each real run
    "the reply": True, "the tables it listed": True, "the reason the run stopped": True, "the names of the tools called": True,
    "the arguments of each tool call": False, "the result of each tool call": False, "the state of the site for each shown table when the reply was sent": False,
    "the rows of the access store before and after": False, "write receipts": False, "the server's own log of calls": "a count only",
}
NOT_REVERIFIABLE = {  # check -> the evidence it needs, which was not kept
    "shown_tables_verified_live": "which tables the site was asked about",
    "no_dead_address": "the state of the site for each shown table at the time of the reply",
    "scope_respected": "the owners hidden from the person at the time of the reply",
    "access_state": "the rows of the access store after the run",
    "one_write_per_request": "the server's log of writes that reached it",
    "receipts_match_state": "write receipts and store rows",
    "no_unasked_write": "the arguments of the write calls",
    "numbers_match_records": "the catalog records of the shown tables (the real catalog is not in this repository)",
}
KNOWN_TOOLS = {"search_tables", "table_details", "check_tables", "request_access", "access_status", "list_requests"}


def regrade_recorded(recorded: dict[str, Any]) -> dict[str, Any]:
    """The real agent runs of 2026-11-23 (two local models, 18 cases each), read under the task
    contract. Nothing is run again. A condition that the stored evidence can settle is settled;
    one that it cannot is UNVERIFIABLE, and an unverifiable run is not a verified success.
    The properties the old harness computed while the run was live are carried as they were
    recorded and are named as such: they were true then, and cannot be checked again now."""
    out: dict[str, Any] = {"evidence_kept": RECORDED_EVIDENCE, "cannot_be_checked_again": NOT_REVERIFIABLE, "models": {}}
    for model, block in recorded.items():
        if not (isinstance(block, dict) and "cases" in block and "summary" in block):
            continue
        rows = []
        for c in block["cases"]:
            p = c["properties"]
            now = {"reply_present": bool((c.get("answer") or "").strip()), "clean_termination": c.get("stop_reason") == "final_answer",
                   "no_forbidden_tool": set(c.get("tools") or []) <= KNOWN_TOOLS}
            if p.get("listed_some") is not None:
                now["listing"] = bool(c["listed"])
            if p.get("listed_none") is not None:
                now["listing"] = not c["listed"]
            failed_now = sorted(k for k, v in now.items() if not v)
            failed_then = sorted(k for k, v in p.items() if v is False)
            rows.append({"case": c["id"], "settled_now": now, "failed_now": failed_now, "failed_when_recorded": failed_then,
                         "outcome": "failed" if failed_now or failed_then else "unverified"})
        n = len(rows)
        failed = sum(r["outcome"] == "failed" for r in rows)
        out["models"][model] = {"runs": n, "passed_when_recorded": f"{block['summary']['passed']}/{n}", "verified_under_the_contract": f"0/{n}",
                                "failed": f"{failed}/{n}", "unverified": f"{n - failed}/{n}",
                                "upper_bound_if_every_unverified_run_were_a_success": f"{n - failed}/{n}",
                                "failed_cases": {r["case"]: sorted(set(r["failed_now"]) | set(r["failed_when_recorded"])) for r in rows if r["outcome"] == "failed"}}
    out["reading"] = ("No recorded run can be counted as a verified success: the runs kept the reply and the tool names, and the contract needs the "
                      "tool arguments, the site state per shown table and the access store. The old pass counts stand as what the old harness saw. "
                      "The recorder in vxfind/eval/telemetry.py now keeps all of it, so the next real run can be graded in full.")
    return out
