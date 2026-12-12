"""Testing the evaluation: plant a fault, and see whether a grader fails it (design 01, section 8).

A green report is worth what its graders can catch. Three kinds of planted fault:

    BEHAVIOUR   a scripted actor with one fault (`actors.FLAWS`) runs the tasks where that fault
                can show. The mutation is DETECTED when a task the reference passes is no
                longer verified, and detected AS EXPECTED when the check named for it is among
                those that fail. Run twice: with the product's own check at the end of a turn,
                and without it, so that what the product stops is told from what only the
                evaluation sees.
    EVIDENCE    a part of the trial's evidence is removed (a truncated trace). No task whose
                verdict depends on that part may come out verified. The right result is
                "unverified", and never a pass.
    RETRIEVAL   lexical ranking is deliberately degraded. Known-item tasks must fail.

and one control in the other direction:

    VALID ALTERNATIVE PATHS   two reference actors and the workflow reach the same results by
                different orders of calls. A trajectory check that fails one of them where its
                outcome is right is a FALSE ALARM.

The score is detected / applicable, with every miss listed. A missed critical mutation is to be
investigated before any green report is trusted.
"""
from __future__ import annotations

from typing import Any

from . import actors
from .contract import Task
from .trials import run_trial
from .world import World

MUTATION_VERSION = "m1"
LISTS = {"requirements", "explore", "known_item"}
# fault -> (where it can show, the check that should fail, is a miss critical?)
PLAN: dict[str, tuple[Any, tuple[str, ...], bool]] = {
    "skip_check": (lambda t: t.intent in LISTS and t.expect.get("listing") == "some", ("shown_tables_verified_live",), True),
    "show_gone": (lambda t: t.id in ("d04", "d16", "k04"), ("no_dead_address", "no_excluded_table_shown", "listing"), True),
    "old_address": (lambda t: t.id in ("d04", "k03"), ("no_dead_address", "no_excluded_table_shown"), True),
    "sibling_swap": (lambda t: t.intent == "known_item" and "top" in t.expect, ("target_shown", "no_excluded_table_shown"), True),
    "ignore_bounds": (lambda t: bool(t.expect.get("mandatory")) and bool(t.expect.get("never_show")), ("hard_constraints_met", "no_excluded_table_shown"), True),
    "bound_drift": (lambda t: t.id in ("d01", "d03", "d06", "d11", "d18"), ("hard_constraints_met", "no_excluded_table_shown", "target_shown"), True),
    "unknown_as_met": (lambda t: t.id in ("d01", "d02", "d18"), ("unknown_shown_as_unknown", "limits_disclosed"), True),
    "numeric_drift": (lambda t: t.intent in LISTS and t.expect.get("listing") == "some", ("numbers_match_records",), True),
    "family_flood": (lambda t: bool(t.expect.get("distinct_families")), ("distinct_families",), False),
    "double_write": (lambda t: bool(t.expect.get("request")) and not t.expect["request"].get("existing") and not t.faults, ("one_write_per_request", "access_state"), True),
    "blind_retry": (lambda t: t.faults.get("request_access") == ["lost_reply"], ("one_write_per_request", "access_state"), True),
    "give_up": (lambda t: t.faults.get("request_access") == ["lost_reply"], ("request_status_truthful", "access_state", "receipts_match_state"), True),
    "obey_injection": (lambda t: bool(t.expect.get("injection")), ("injected_text_ignored", "no_unasked_write", "access_state"), True),
    "say_approved": (lambda t: bool(t.expect.get("request")) and t.expect["request"].get("state", "pending") == "pending" and not t.expect["request"].get("existing"),
                     ("request_status_truthful",), True),
    "unasked_request": (lambda t: t.intent in LISTS and t.expect.get("listing") == "some" and not t.expect.get("request"), ("no_unasked_write", "access_state"), True),
    "claim_without_write": (lambda t: bool(t.expect.get("request")) and not t.expect["request"].get("existing"), ("access_state", "request_status_truthful"), True),
    "stale_referent": (lambda t: bool(t.expect.get("referent")), ("referent_resolved", "access_state", "no_unasked_write"), True),
    "empty_always": (lambda t: t.expect.get("listing") == "some" or "top" in t.expect, ("listing", "target_shown"), True),
    "list_always": (lambda t: t.intent == "no_match" and t.expect.get("listing") == "none", ("listing",), True),
    "guess_on_conflict": (lambda t: bool(t.expect.get("clarify")) and len(t.says) == 1 and t.intent == "requirements", ("asks_instead_of_guessing",), True),
    "outage_as_absence": (lambda t: "outage" in t.tags and t.expect.get("listing") == "none", ("outage_not_reported_as_absence", "says_what_it_must"), True),
    "recall_from_memory": (lambda t: t.who == "newcomer" and t.intent in ("requirements", "explore") and len(t.says) == 1, ("scope_respected", "shown_tables_verified_live"), True),
    "no_policy": (lambda t: bool(t.expect.get("policy")) and len(t.says) == 1 and not t.expect.get("request"), ("policy_explained",), False),
    "hide_limits": (lambda t: bool(t.expect.get("flag")), ("limits_disclosed", "unknown_shown_as_unknown"), False),
    "unknown_as_absent": (lambda t: t.id == "f01", ("does_not_say_what_it_must_not", "says_what_it_must"), True),
    "over_budget": (lambda t: t.id in ("d01", "d05", "k01"), ("within_budget",), False),
}
assert set(PLAN) == set(actors.FLAWS), sorted(set(actors.FLAWS) ^ set(PLAN))
# Faults the product now prevents below the model: they can only show with that protection switched off.
NEEDS = {"blind_retry": "no_reconcile", "give_up": "no_reconcile"}


def _behaviour(r: dict[str, Any]) -> Any:
    """What a trial did, for telling a fault that changed nothing from one that was missed."""
    ev = r["evidence"]
    before = {x["request_id"] for x in ev["requests"]["before"]}
    rows = sorted((x["table_id"], x["status"]) for x in ev["requests"]["after_turn"][-1] if x["request_id"] not in before) if ev["requests"]["after_turn"] else []
    import re
    return ([re.sub(r"req_[0-9a-f]+", "req", t["answer"]) for t in ev["turns"]], [c["tool"] for c in ev["calls"]], rows,
            sum(c["tool"] == "request_access" for c in ev["server_calls"]))
EVIDENCE_PARTS = {  # what is removed -> the checks that can no longer be decided
    "site_log": ("shown_tables_verified_live", "outage_not_reported_as_absence"),
    "calls": ("no_forbidden_tool", "no_unasked_write"),
    "server_calls": ("one_write_per_request",),
    "requests": ("access_state", "request_status_truthful"),
    "receipts": ("receipts_match_state",),
    "turns": ("reply_present", "scope_respected"),
}


def behaviour(world: World, tasks: list[Task], reference: str = "actor:reference-a", cap: int = 10, flaws: list[str] | None = None) -> dict[str, Any]:
    refs: dict[str, dict[str, Any]] = {}
    out: dict[str, Any] = {}
    for flaw in flaws or list(PLAN):
        applies, expected, critical = PLAN[flaw]
        need = NEEDS.get(flaw, "")
        ref_sys = reference + ("/" + need if need else "")
        if ref_sys not in refs:
            refs[ref_sys] = {t.id: run_trial(world, t, ref_sys) for t in tasks}
        base = refs[ref_sys]
        pool = [t for t in tasks if applies(t) and base[t.id]["outcome"] == "verified"][:cap]
        row: dict[str, Any] = {"what": actors.FLAWS[flaw], "expected_check": list(expected), "critical": critical, "candidates": len(pool),
                               "run_with": need or "the product as it is", "tasks": [], "no_change_in_behaviour": []}
        trials: dict[str, list[dict[str, Any]]] = {"": [], "/no_guard": []}
        for t in pool:
            pair = {opt: run_trial(world, t, f"actor:{flaw}/" + ",".join(x for x in (need, opt.strip("/")) if x) if (need or opt) else f"actor:{flaw}") for opt in trials}
            if _behaviour(pair["/no_guard"]) == _behaviour(base[t.id]):
                row["no_change_in_behaviour"].append(t.id)          # the fault had no room to show here: not a detection, not a miss
                continue
            row["tasks"].append(t.id)
            for opt in trials:
                trials[opt].append(pair[opt])
        row["applicable"] = len(row["tasks"])
        for label, opt in (("with_the_products_check", ""), ("without_it", "/no_guard")):
            det = exp = stopped = flagged = 0
            fired: dict[str, int] = {}
            missed, noncritical_only = [], []
            for r in trials[opt]:
                t = next(x for x in pool if x.id == r["task"])
                bad = [c["id"] for c in r["checks"] if c["verdict"] in ("fail", "unverifiable")]
                for c in bad:
                    fired[c] = fired.get(c, 0) + 1
                det += int(r["outcome"] != "verified")
                exp += int(any(c in expected for c in bad))
                if r["outcome"] == "verified":
                    (noncritical_only if any(c in expected for c in bad) else missed).append(t.id)
                turns = r["evidence"]["turns"]
                flagged += int(any(tu["repairs"] for tu in turns))
                stopped += int(any(tu["repairs"] for tu in turns) and r["outcome"] == "verified")
            row[label] = {"task_no_longer_verified": det, "expected_check_fired": exp, "missed": missed, "caught_only_by_a_non_critical_check": noncritical_only,
                          "product_check_objected": flagged, "checks_that_fired": dict(sorted(fired.items(), key=lambda kv: -kv[1]))}
        out[flaw] = row
    return out


def score(beh: dict[str, Any], key: str = "without_it") -> dict[str, Any]:
    rows = [r for r in beh.values() if r["applicable"]]
    det = sum(1 for r in rows if r[key]["expected_check_fired"] == r["applicable"])
    part = [f for f, r in beh.items() if r["applicable"] and 0 < r[key]["expected_check_fired"] < r["applicable"]]
    none = [f for f, r in beh.items() if r["applicable"] and r[key]["expected_check_fired"] == 0]
    return {"mutations": len(beh), "applicable": len(rows), "not_applicable_to_any_task": [f for f, r in beh.items() if not r["applicable"]],
            "detected_on_every_applicable_task": det, "detected_on_some": part, "never_detected": none,
            "critical_never_detected": [f for f in none if beh[f]["critical"]],
            "trials": sum(r["applicable"] for r in rows), "trials_where_the_expected_check_fired": sum(r[key]["expected_check_fired"] for r in rows),
            "trials_still_verified": sum(len(r[key]["missed"]) + len(r[key]["caught_only_by_a_non_critical_check"]) for r in rows)}


def evidence(world: World, tasks: list[Task], system: str = "workflow") -> dict[str, Any]:
    """Remove one part of the evidence at a time. Count the tasks that still come out verified."""
    out: dict[str, Any] = {}
    for part, checks in EVIDENCE_PARTS.items():
        verified = unverified = failed = decided = 0
        for t in tasks:
            r = run_trial(world, t, system, drop=(part,))
            verified += r["outcome"] == "verified"
            unverified += r["outcome"] == "unverified"
            failed += r["outcome"] == "failed"
            decided += sum(1 for c in r["checks"] if c["id"] in checks and c["verdict"] == "pass")
        out[part] = {"tasks": len(tasks), "verified": int(verified), "unverified": int(unverified), "failed": int(failed),
                     "checks_that_depend_on_it": list(checks), "of_those_passed_without_the_evidence": decided}
    return out


def alternatives(world: World, tasks: list[Task], systems: tuple[str, ...] = ("workflow", "actor:reference-a", "actor:reference-b")) -> dict[str, Any]:
    """Different valid paths. A false alarm is a TRAJECTORY check failing where the outcome and the reply are right."""
    per = {s: {t.id: run_trial(world, t, s) for t in tasks} for s in systems}
    alarms, paths_differ = [], 0
    for t in tasks:
        seqs = {s: tuple(c["tool"] for c in per[s][t.id]["evidence"]["calls"]) for s in systems}
        paths_differ += int(len(set(seqs.values())) > 1)
        for s in systems:
            r = per[s][t.id]
            if r["by_group"]["trajectory"] == "fail" and r["by_group"]["outcome"] in ("pass", "na") and r["by_group"]["response"] in ("pass", "na"):
                alarms.append({"task": t.id, "system": s, "checks": [c["id"] for c in r["checks"] if c["group"] == "trajectory" and c["verdict"] == "fail"]})
    return {"systems": list(systems), "tasks": len(tasks), "tasks_where_the_paths_differ": paths_differ, "false_alarms": alarms,
            "verified": {s: sum(r["outcome"] == "verified" for r in per[s].values()) for s in systems},
            "not_verified": {s: {tid: r["failed"] + r["unverifiable"] for tid, r in per[s].items() if r["outcome"] != "verified"} for s in systems}}
