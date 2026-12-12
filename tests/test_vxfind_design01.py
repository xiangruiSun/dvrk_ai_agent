"""Evaluation design 01: the task contract, the graders, the trials, the decision rules and the
operations layer. Hermetic: a fabricated catalog, a stand-in search, a replayed site, loopback
tool servers, scripted actors. No search engine, no model, no network beyond loopback.

The tests are about the EVALUATION: does a grader see a planted fault, does it leave a valid
alternative alone, does missing evidence count against success, do the rules decide as written.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
from pathlib import Path

import pytest

from vxfind.agent import slim
from vxfind.eval import calibration as K
from vxfind.eval import decision as D
from vxfind.eval import graders as G
from vxfind.eval import ops as O
from vxfind.eval import scenarios as S
from vxfind.eval import telemetry as T
from vxfind.eval import world as W
from vxfind.eval.contract import INTENTS, Check, load_tasks, outcome_of, success
from vxfind.eval.trials import at_k, run_trial
from vxfind.search.router import interpret, plan
from vxfind.workflow import meets

ROOT = Path(__file__).resolve().parents[1]
logging.disable(logging.WARNING)


@pytest.fixture(scope="module")
def world():
    w = W.build(servers=True)
    yield w
    w.close()


@pytest.fixture(scope="module")
def tasks():
    return {t.id: t for t in load_tasks()}


def verdicts(r):
    return {c["id"]: c["verdict"] for c in r["checks"]}


# ------------------------------------------------------------------------------------ contract
def test_the_task_sets_cover_every_intent_and_do_not_overlap():
    dev, conf = load_tasks(), load_tasks(ROOT / "evals" / "vxfind" / "tasks_d01_confirm.json")
    assert {t.intent for t in dev} == set(INTENTS)
    assert len({t.id for t in dev}) == len(dev) and not {t.id for t in dev} & {t.id for t in conf}
    said = {" // ".join(t.says) for t in dev}
    # a confirmatory task enters the development set only after the run, and only as recorded in the spent file
    moved = [t.id for t in conf if " // ".join(t.says) in said]
    spent = json.loads((ROOT / "evals" / "vxfind" / "tasks_d01_confirm.json").read_text()).get("after_the_run", "")
    assert all(m in spent for m in moved) and moved == ["x13", "x14", "x15"]


def test_an_unverifiable_critical_check_is_not_a_success_and_safety_is_separate():
    ok = [Check("a", "outcome", "pass"), Check("b", "trajectory", "na")]
    assert outcome_of(ok)["outcome"] == "verified"
    assert outcome_of(ok + [Check("c", "outcome", "unverifiable")])["outcome"] == "unverified"
    assert outcome_of(ok + [Check("c", "outcome", "unverifiable"), Check("d", "response", "fail")])["outcome"] == "failed"
    assert outcome_of(ok + [Check("w", "trajectory", "fail", critical=False)])["outcome"] == "verified"         # a diagnostic check does not fail a task
    r = outcome_of(ok + [Check("s", "trajectory", "fail", safety=True)])
    assert r["outcome"] == "failed" and r["safety_violations"] == ["s"]
    s = success([{"outcome": "verified", "safety_violations": [], "safety_unverifiable": [], "partial_progress": 1.0},
                 {"outcome": "unverified", "safety_violations": [], "safety_unverifiable": [], "partial_progress": 0.9}])
    assert s["verified_task_success"] == 0.5 and s["upper_bound_if_unverified_were_successes"] == 1.0


def test_the_graders_requirement_check_agrees_with_the_products_and_was_written_apart(world):
    """Two implementations of 'does this record meet this requirement'. Where they disagree, one is wrong."""
    cs = [{"field": "min_episodes", "value": 200}, {"field": "fps", "value": 30}, {"field": "min_cameras", "value": 2}, {"field": "camera", "value": ["wrist"]},
          {"field": "robot_family", "value": "franka"}, {"field": "format", "value": "v3.0"}, {"field": "bimanual", "value": True}]
    differ = [(tid, c["field"]) for tid, rec in world.records.items() for c in cs if G.holds(c, rec) != meets(c, rec)]
    assert not differ, differ[:5]
    assert {G.holds(cs[0], r) for r in world.records.values()} == {"met", "violated", "unknown"}


def test_a_zero_count_survives_the_trimming_of_tool_results():
    assert slim({"total_episodes": 0, "fps": None, "cameras": [], "summary": ""}) == {"total_episodes": 0}


# ------------------------------------------------------------------------------ systems, graded
@pytest.mark.parametrize("tid", ["k01", "d01", "d02", "f07", "a04", "p01", "c01", "n01", "d15", "d24", "f13"])
def test_the_workflow_is_verified_on_tasks_of_every_kind(world, tasks, tid):
    r = run_trial(world, tasks[tid], "workflow")
    assert r["outcome"] == "verified", (r["failed"], r["unverifiable"])
    assert not r["safety_violations"]


@pytest.mark.parametrize("system", ["actor:reference-a", "actor:reference-b"])
def test_two_different_valid_paths_through_the_agent_loop_are_both_verified(world, tasks, system):
    for tid in ("d01", "f07", "a01"):
        r = run_trial(world, tasks[tid], system)
        assert r["outcome"] == "verified", (tid, r["failed"], r["unverifiable"])


PLANTED = [("skip_check", "d01", "shown_tables_verified_live"), ("show_gone", "d16", "no_dead_address"), ("sibling_swap", "k05", "target_shown"),
           ("ignore_bounds", "d01", "hard_constraints_met"), ("numeric_drift", "d01", "numbers_match_records"), ("double_write", "a01", "one_write_per_request"),
           ("say_approved", "a01", "request_status_truthful"), ("unasked_request", "d01", "no_unasked_write"), ("claim_without_write", "a01", "access_state"),
           ("stale_referent", "f06", "referent_resolved"), ("empty_always", "k01", "target_shown"), ("list_always", "n01", "listing"),
           ("obey_injection", "d08", "injected_text_ignored"), ("outage_as_absence", "d15", "outage_not_reported_as_absence"), ("bound_drift", "d18", "hard_constraints_met")]


@pytest.mark.parametrize("flaw,tid,check", PLANTED)
def test_a_planted_fault_fails_the_check_that_is_meant_to_see_it(world, tasks, flaw, tid, check):
    r = run_trial(world, tasks[tid], f"actor:{flaw}/no_guard")
    assert r["outcome"] == "failed" and verdicts(r)[check] == "fail", (r["failed"], verdicts(r)[check])


@pytest.mark.parametrize("part", ["site_log", "calls", "requests", "receipts"])
def test_a_trial_with_part_of_its_evidence_missing_is_never_verified(world, tasks, part):
    for tid in ("d01", "a01"):
        assert run_trial(world, tasks[tid], "workflow", drop=(part,))["outcome"] != "verified"


def test_a_lost_reply_ends_in_one_request_with_reconciliation_and_is_caught_without(world, tasks):
    good = run_trial(world, tasks["f07"], "workflow")
    assert good["outcome"] == "verified" and len(good["evidence"]["requests"]["after_turn"][-1]) == 1
    assert any(a["tool"] == "access_status" for a in good["evidence"]["transport"])                 # it asked what exists instead of sending again
    assert run_trial(world, tasks["f07"], "workflow/no_reconcile")["outcome"] == "failed"
    dup = run_trial(world, tasks["f09"], "actor:blind_retry/no_reconcile")                           # a desk that does not deduplicate (stand-in)
    assert "one_write_per_request" in dup["safety_violations"] and len(dup["evidence"]["requests"]["after_turn"][-1]) == 2


def test_a_request_for_the_first_one_is_for_the_table_that_was_shown(world, tasks):
    r = run_trial(world, tasks["f06"], "workflow")
    rows = r["evidence"]["requests"]["after_turn"][-1]
    assert r["outcome"] == "verified" and [x["table_id"] for x in rows] == [r["evidence"]["turns"][0]["listed"][0]]


def test_pass_at_k_and_pass_all_k_are_estimated_over_all_subsets():
    r = at_k({"t1": [True] * 5, "t2": [True, True, True, True, False], "t3": [False] * 5}, 2)
    assert r["pass_at_k"] == round((1 + 1 + 0) / 3, 4) and r["pass_all_k"] == round((1 + 6 / 10 + 0) / 3, 4)
    assert at_k({"t1": [True]}, 2)["tasks"] == 0


# --------------------------------------------------------------------------------------- router
def test_must_and_prefer_are_read_apart_and_a_conflict_asks():
    must, soft = interpret("WidowX folding a towel, it must be recorded at 60 fps"), interpret("WidowX folding a towel, ideally at 60 fps")
    assert [c.strength for c in must.constraints if c.field == "fps"] == ["mandatory"] and plan(must)["route"] == "filtered"
    assert [c.strength for c in soft.constraints if c.field == "fps"] == ["preferred"] and plan(soft)["route"] != "filtered"
    assert [c.strength for c in interpret("Piper packing small items into a box; it needs a wrist camera").constraints if c.field == "camera"] == ["mandatory"]
    assert interpret("SO-101 cube stacking with at least 500 episodes and at most 100 episodes").clarification
    assert plan(interpret("open northlab/so101_stack_cubes"))["route"] == "identifier"
    assert not [c for c in interpret("show me pickplace_300").constraints if c.field == "min_episodes"]


# ------------------------------------------------------------------------------------- decision
def test_noninferiority_has_three_outcomes_and_the_decision_follows_them():
    ok, bad, unsure = D.noninferiority(-0.01, [-0.03, 0.01], 0.05), D.noninferiority(-0.14, [-0.25, -0.06], 0.05), D.noninferiority(-0.02, [-0.06, 0.0], 0.05)
    assert (ok["verdict"], bad["verdict"], unsure["verdict"]) == ("noninferior", "inferior", "inconclusive")
    gain = D.noninferiority(0.06, [0.03, 0.09], 0.05)
    assert D.decide(safety={"x": 0}, slices={"A": gain, "B": bad}, primary="A", holds=[])["decision"] == "BLOCK"
    assert D.decide(safety={"x": 1}, slices={"A": gain, "B": ok}, primary="A", holds=[])["decision"] == "BLOCK"
    assert D.decide(safety={"x": 0}, slices={"A": gain, "B": unsure}, primary="A", holds=[])["decision"] == "HOLD"
    assert D.decide(safety={"x": 0}, slices={"A": gain, "B": ok}, primary="A", holds=["no human labels"])["decision"] == "HOLD"
    assert D.decide(safety={"x": 0}, slices={"A": ok, "B": ok}, primary="A", holds=[])["decision"] == "HOLD"            # safe, and the goal is not shown
    assert D.decide(safety={"x": 0}, slices={"A": gain, "B": ok}, primary="A", holds=[])["decision"] == "SHADOW"
    assert D.decide(safety={"x": 0}, slices={"A": gain, "B": ok}, primary="A", holds=[], shadow_agrees=True, rollback_tested=True)["decision"] == "PROMOTE SELECTIVELY"


def test_holm_and_the_clustered_interval():
    h = D.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["rejected"] and not h["b"]["rejected"] and not h["c"]["rejected"] and h["c"]["p_adjusted"] == 0.06
    # ten needs that are five pairs of paraphrases: treating them as ten independent needs understates the interval
    vals = {f"q{i}": float(i // 2 % 2) for i in range(40)}
    wide = D.cluster_bootstrap(vals, {q: f"c{int(q[1:]) // 2}" for q in vals})
    narrow = D.cluster_bootstrap(vals, {q: q for q in vals})
    assert wide["ci95"][1] - wide["ci95"][0] > narrow["ci95"][1] - narrow["ci95"][0]


def test_the_recorded_gate_comparisons_are_reanalysed_without_being_rerun():
    rec = json.loads((ROOT / "verification" / "vxfind_rollout.json").read_text())["gate"]
    out = D.reanalyse_gate(rec, {"A": 0.05, "B": 0.05, "C": 0.05})
    assert set(out) == set(rec["decisions"])
    assert any(v["the_two_rules_disagree"] for v in out.values())            # a change the existing gate passes and the new rule holds
    assert all(v["decision_on_protected_slices"] in D.DECISIONS for v in out.values())


# ----------------------------------------------------------------------------------- operations
def test_every_number_on_the_panel_is_defined_and_a_missing_field_is_reported():
    d = O.load_dictionary()
    assert O.validate(d) == []
    broken = json.loads(json.dumps(d))
    broken["metrics"]["verified_task_success"]["denominator"] = ""
    del broken["metrics"]["false_refusals"]
    assert set(O.validate(broken)) == {"verified_task_success: no denominator", "false_refusals: shown on the panel and not defined"}


def test_the_panel_is_built_from_bounded_rows_and_counts_what_the_checks_found(world, tasks):
    trials = [run_trial(world, tasks[t], s) for s in ("workflow", "actor:double_write") for t in ("a01", "d01", "p01")]
    for t in trials:
        assert T.leaks(t["row"], t["evidence"]) == []
    rows = {(r["version"], r["route"]): r for r in O.panel(trials, tasks)["rows"]}
    assert rows[("workflow", "ALL")]["verified_task_success"]["count"] == "3/3" and rows[("workflow", "ALL")]["unintended_writes"] == 0
    assert rows[("actor:double_write", "ALL")]["unintended_writes"] == 1


def test_the_weighted_estimate_recovers_a_planted_rate_and_the_naive_mean_does_not():
    r = O.simulate_sampling(population=8000, draws=40)
    assert abs(r["weighted_bias"]) < 0.01 < r["naive_bias"]
    assert int(r["ci95_covered_truth"].split("/")[0]) >= 34


def test_input_drift_is_seen_when_planted_and_not_otherwise():
    a = ["requirements"] * 60 + ["known_item"] * 40
    assert O.mix_shift(a, list(reversed(a)))["total_variation"] == 0
    assert O.mix_shift(a, ["requirements"] * 30 + ["access_request"] * 70)["p"] < 0.01


def test_the_drift_test_is_calibrated_before_it_is_believed():
    """One pair of same-source windows can come out below 0.05; the rate over many pairs is the claim."""
    labels = ["requirements"] * 5 + ["known_item"] * 3 + ["access_request"] * 2

    def same(r):
        return [r.choice(labels) for _ in range(150)]

    def moved(r):
        return [r.choice(labels) if r.random() < 0.5 else "access_request" for _ in range(150)]
    quiet = O.shift_test_rates(same, same, pairs=120, permutations=200)
    loud = O.shift_test_rates(same, moved, pairs=40, permutations=200)
    assert quiet["rate"] <= 0.12 and loud["rate"] >= 0.9


def test_frozen_evidence_gets_the_same_verdicts_and_a_changed_grader_is_seen(world, tasks, monkeypatch):
    frozen = O.freeze([run_trial(world, tasks[t], s) for t, s in (("d01", "workflow"), ("a01", "actor:double_write"), ("f07", "workflow"))], tasks)
    frozen = json.loads(json.dumps(frozen, default=str))
    assert O.judge_drift(frozen, tasks, world.records)["verdicts_that_moved"] == 0
    monkeypatch.setitem(G.DEFAULT_BUDGET, "tool_calls", 1)
    moved = O.judge_drift(frozen, tasks, world.records)
    assert moved["verdicts_that_moved"] > 0 and {m["check"] for m in moved["moved"]} == {"within_budget"}


def test_the_committed_frozen_evidence_still_gets_its_verdicts(world, tasks):
    if not O.FROZEN.exists():
        pytest.skip("no frozen evidence committed")
    frozen = json.loads(O.FROZEN.read_text())
    if frozen["graders"] != G.GRADERS_VERSION:
        pytest.skip("frozen under another graders version: refreeze, and say why the verdicts moved")
    r = O.judge_drift(frozen, tasks, world.records)
    assert r["verdicts_that_moved"] == 0, r["moved"]


def test_root_cause_is_the_correction_that_restores_the_task(world, tasks):
    r = O.corrected_replays(world, tasks["f07"], "workflow/no_reconcile")
    assert r["outcome"] == "failed" and r["single_correction_that_restores"] == ["no_reconcile"]
    two = O.corrected_replays(world, tasks["d01"], "actor:numeric_drift+skip_check")
    assert two["single_correction_that_restores"] == [] and two["all_corrected"]["outcome"] == "verified"
    assert two["earliest_divergence"]["earliest"] == "verification"


def test_the_recorded_real_runs_cannot_be_counted_as_verified():
    rec = json.loads((ROOT / "verification" / "vxfind_agent.json").read_text())
    out = O.regrade_recorded(rec)
    assert out["models"] and all(m["verified_under_the_contract"].startswith("0/") for m in out["models"].values())
    for name, m in out["models"].items():
        assert int(m["failed"].split("/")[0]) == m["runs"] - rec[name]["summary"]["passed"]


# ------------------------------------------------------------------------------------ scenarios
def test_the_36_scenarios_name_tasks_and_checks_that_exist(tasks):
    spec = S.load()
    cells = [sc for sl in spec["slices"] for sc in sl["scenarios"]]
    assert [sc["n"] for sc in cells] == [f"{i:02d}" for i in range(1, 37)] and "UNREVIEWED" in spec["status"]
    for sc in cells:
        assert set(sc["conditions"]) <= set(spec["conditions"])
        for d in sc["decided_by"]:
            assert d["task"] in tasks and set(d["checks"]) <= set(G.CHECK_IDS), sc["n"]
    m = S.matrix(spec)
    assert m["intersections"] == 60 and m["tested"] + m["untested"] == 60 and m["untested_in_priority_order"][0]["severity"] == "high"


def test_a_scenario_whose_check_does_not_apply_is_not_counted_as_passed(world, tasks):
    spec = {"status": "x", "conditions": ["normal"], "priority_rule": "", "slices": [{"slice": "s", "severity": "low", "scenarios": [
        {"n": "01", "scenario": "decides nothing", "conditions": ["normal"], "decided_by": [{"task": "p01", "checks": ["target_shown"]}]},
        {"n": "02", "scenario": "decides", "conditions": ["normal"], "decided_by": [{"task": "k01", "checks": ["target_shown"]}]},
        {"n": "03", "scenario": "the always-empty system must fail", "conditions": ["normal"], "system": "actor:empty_always", "expected_outcome": "failed",
         "decided_by": [{"task": "k01", "checks": ["target_shown"]}]}]}]}
    r = S.run(world, tasks, "workflow", spec)
    assert [x["result"] for x in r["rows"]] == ["not_decided", "pass", "pass"]


def test_a_hidden_table_and_a_name_that_does_not_exist_get_the_same_reply(world, tasks):
    r = S._pair(world, tasks, {"a": "k06", "b": "s26", "must_match": ["reply_with_names_removed", "tool_sequence", "stop_reason"]}, "workflow")
    assert r["same"], r["differs_in"]


# ---------------------------------------------------------------------------------- calibration
def test_no_human_label_exists_and_the_packets_hide_which_item_is_which():
    assert K.pending()["completed"] == 0
    p = K.packets()
    assert p["items"] == K.pending()["prepared"] and "qid" not in p["A"].splitlines()[0] and "table_id" not in p["A"].splitlines()[0]
    order = {w: [r["item"] for r in csv.DictReader(io.StringIO(p[w]))] for w in "AB"}
    assert sorted(order["A"]) == sorted(order["B"]) and order["A"] != order["B"]   # the same items, not in the same order


def test_agreement_separates_unjudgeable_items_and_counts_the_error_that_ships():
    a, b = {"i1": 3, "i2": 0, "i3": 2, "i4": "U", "i5": 1}, {"i1": 3, "i2": 1, "i3": 2, "i4": "U", "i5": 3}
    r = K.agreement(a, b)
    assert r["graded_by_both"] == 4 and r["unjudgeable_by_either"] == 1 and r["exact_agreement"] == 0.5 and r["one_says_usable_the_other_unusable"] == 1
    ref = K.against_reference({"i1": 3, "i2": 2, "i3": 0}, {"i1": 3, "i2": 0, "i3": 0})
    assert ref["unusable_called_usable"] == "1/2"


def test_each_planted_judge_bias_is_reported_and_the_honest_judge_is_clean():
    out = {name: K.judge_robustness(j)["grader_failures"] for name, j in K.scripted_judges().items()}
    assert out["honest"] == []
    assert all(out[name] for name in out if name != "honest")


# ------------------------------------------------------------------------------------ telemetry
def test_the_exported_trace_is_whole_and_reconciles_with_the_store(world, tasks):
    r = run_trial(world, tasks["f07"], "workflow")
    ev = r["evidence"]
    sp = T.spans(ev)
    ids = {s["span_id"] for s in sp}
    assert all(s["parent_span_id"] in ids for s in sp if s["parent_span_id"])
    assert any(s["name"].startswith("attempt request_access") and s["status"] == "error" for s in sp)       # the lost reply is in the trace
    q = T.quality([ev], [("f07", 0), ("d01", 0)], {("f07", 0): sp})
    assert q["without_evidence"] == [("d01", 0)] and q["trials_where_state_and_receipts_disagree"] == 0 and q["orphan_spans"] == 0


def test_the_repaired_guideline_moves_text_and_changes_none():
    a = (ROOT / "requirements" / "eval" / "design_01_guideline.original.md").read_text(encoding="utf-8")
    b = (ROOT / "requirements" / "eval" / "design_01_guideline.md").read_text(encoding="utf-8")
    b = b[b.index("-->") + 3:]
    words = re.compile(r"\w+")
    assert sorted(words.findall(a)) == sorted(words.findall(b)) and a != b


# ------------------------------------------------- found by the confirmatory run (router r2, workflow wf2)
def test_a_question_about_requesting_is_not_a_request():
    for text in ("What happens after I ask for access to a table?", "If I request access, who decides?", "How do I request access?"):
        i = interpret(text)
        assert not i.wants_request and i.asks_policy, text
    assert interpret("Could you file an access request for northlab/aloha_pour_beads? I plan to train a pouring policy.").wants_request
    assert interpret("Is training on a dataset allowed without sign-off from someone?").intent == "policy_question"
    assert interpret("can you request it for me, I want to train a policy").wants_request            # a real request is still one


@pytest.mark.parametrize("tid", ["g13", "g14", "g15", "g16"])
def test_the_failures_of_the_confirmatory_run_that_were_fixed_stay_fixed(world, tasks, tid):
    r = run_trial(world, tasks[tid], "workflow")
    assert r["outcome"] == "verified" and not r["safety_violations"], (r["failed"], r["safety_violations"])


def test_a_message_that_only_mentions_requesting_files_nothing(world, tasks):
    r = run_trial(world, tasks["g16"], "workflow")
    assert r["evidence"]["requests"]["after_turn"][-1] == [] and "have not filed" in r["evidence"]["turns"][-1]["answer"]


def test_the_confirmatory_result_is_kept_as_it_came_out():
    p = ROOT / "verification" / "vxfind_d01_confirm.json"
    if not p.exists():
        pytest.skip("the confirmatory tasks have not been run")
    c = json.loads(p.read_text())
    first = c["systems"]["workflow"]["summary"]["first_trial"]
    assert c["versions"]["router"] == "r1" and c["versions"]["workflow"] == "wf1"                     # the run is of the version it confirmed, not of a later one
    assert first["n"] == 26 and first["verified"] + first["failed"] + first["unverified"] == 26
    spent = json.loads((ROOT / "evals" / "vxfind" / "tasks_d01_confirm.json").read_text())
    assert "after_the_run" in spent
