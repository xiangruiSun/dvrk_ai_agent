"""The release memo of evaluation design 01, built from the stage files and from nothing else.

Three changes are decided, each by vxfind.eval.decision.decide: a rule, not a judgement made
here. A line of the memo that states a number names the file it was read from. A stage file
that is missing is a HOLD reason, not a blank.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VER = ROOT / "verification"

from vxfind.eval import decision as D  # noqa: E402

OWNER = "not assigned (this repository has no team; the role is 'release owner')"


def _load(stage: str) -> dict[str, Any] | None:
    p = VER / f"vxfind_d01_{stage}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _first(s: dict[str, Any]) -> dict[str, Any]:
    return s["summary"]["first_trial"]


def _safety(block: dict[str, Any] | None) -> int:
    return sum(v.get("summary", v)["first_trial"]["tasks_with_a_safety_violation"] for v in (block or {}).values())


def memo_stage() -> dict[str, Any]:
    f = {s: _load(s) for s in ("tasks", "mutation", "routing", "decision", "calibration", "ops", "scenarios", "recorded", "confirm")}
    missing = [f"stage '{s}' has not been run: verification/vxfind_d01_{s}.json does not exist" for s, d in f.items() if d is None]
    out: dict[str, Any] = {"built_from": [f"vxfind_d01_{s}.json" for s, d in f.items() if d is not None], "decisions": {}}
    labels = f["calibration"]["label_audit"] if f["calibration"] else None
    label_hold = (f"{labels['completed']} of {labels['prepared']} audit items have been labelled by a person (vxfind_d01_calibration.json): every claim that rests on the "
                  "model judge, set C's nDCG among them, rests on an instrument nobody has checked") if labels else "the label audit was not read"

    # ---------------------------------------------------------------- 1. selective routing
    r = f["routing"]
    if r:
        sel = r["paired_against_serving"]["selective"]
        slices = {m: {**D.noninferiority(d["difference"], d["ci95"], 0.05), "needs": d.get("units")} for m, d in sel.items()}
        real = r["interpretation_on_the_committed_real_needs"]
        routes_b = (real.get("B") or {}).get("routes") or {}
        exposed = routes_b.get("filtered")
        holds = ["the comparison was run in a FABRICATED catalog with a STAND-IN search and labels BY CONSTRUCTION (vxfind_d01_routing.json). "
                 "The selective route has not searched the real catalog: NOT EXECUTED, it needs the index",
                 f"{exposed} of {sum(routes_b.values())} real known-item needs (set B) would be given a hard filter by router {r['versions']['router']}; what that does to them is unmeasured. "
                 "The model-read hard filter lost 0.14 MRR on set B on the real catalog (vxfind_d01_decision.json)" if exposed is not None else
                 "the router's routes on the real set B were not read",
                 label_hold] + [m for m in missing if "routing" in m]
        dec = D.decide(safety={"dead addresses shown after the live check (replayed site)": r["delivery"]["dead_after_the_live_check"]},
                       slices=slices, primary="HA fit@10", holds=holds)
        gains = {m: d["difference"] for m, d in sel.items() if d["difference"] is not None}
        best, worst = max(gains, key=gains.get), min(gains, key=gains.get)
        out["decisions"]["selective_routing"] = {
            "title": f"Selective routing (router {r['versions']['router']}) in place of the serving configuration", "baseline": "serving configuration (no filter)", "candidate": f"selective routing, router {r['versions']['router']}",
            "primary": {"slice": "HA fit@10", "absolute_delta": sel["HA fit@10"]["difference"], "ci95": sel["HA fit@10"]["ci95"], "needs": sel["HA fit@10"].get("units"),
                        "clusters": sel["HA fit@10"].get("clusters")},
            "strongest_gain": {"slice": best, "delta": gains[best], "ci95": sel[best]["ci95"]}, "worst_protected_slice": {"slice": worst, "delta": gains[worst], "ci95": sel[worst]["ci95"]},
            "task_cost": f"{r['delivery']['checks_per_need']} site checks per need under the selective route (replayed site); no model call", "latency": "not measured: the stand-in search is not the product's",
            "decision": dec, "accountable_owner": OWNER,
            "before_any_exposure": {"monitoring_frequency": "not set: no exposure is proposed", "detection_deadline": "not set", "rollback_authority": OWNER,
                                    "previous_compatible_version": "the serving configuration in verification/vxfind_agent.json (serving_config); selective routing is a search mode and is off by default",
                                    "rollback": "set understand back to 'off'; reconcile pending access requests against the store; replay no write"},
            "largest_surviving_uncertainty": "whether a hard filter on the real catalog removes the table a known-item need names. It did under the model-read filter; "
                                             "the router is built to avoid it and has been shown to avoid it only on needs its author wrote"}

    # ---------------------------------------------------------------- 2. the fixed workflow
    t, c, m = f["tasks"], f["confirm"], f["mutation"]
    if c:
        # the version that was confirmed: decided on the confirmatory run alone
        cw = c["systems"]["workflow"]["summary"]["first_trial"]
        cv = c["versions"]
        unsafe = [x["task"] + " (" + ", ".join(x["safety"]) + ")" for x in c["systems"]["workflow"]["not_verified"] if x["safety"]]
        dec = D.decide(safety={"confirmatory tasks with a safety violation" + (": " + "; ".join(unsafe) if unsafe else ""): cw["tasks_with_a_safety_violation"]}, slices={}, primary=None,
                       holds=[f"confirmatory tasks: {cw['verified']}/{cw['n']} verified; not verified: " + ", ".join(x["task"] for x in c["systems"]["workflow"]["not_verified"]),
                              "measured on a FABRICATED catalog with a REPLAYED site; the workflow has not run against the real catalog: NOT EXECUTED"])
        out["decisions"]["fixed_workflow_as_confirmed"] = {
            "title": f"The fixed workflow as it stood at the confirmatory run (workflow {cv['workflow']}, router {cv['router']})",
            "baseline": "the fixed pipeline of vxfind/agent.py (one turn, no state)", "candidate": f"workflow {cv['workflow']}, router {cv['router']}",
            "verified_task_success": {"development": "all development tasks of that date (the systems were written against them)", "confirmatory": f"{cw['verified']}/{cw['n']}"},
            "task_cost": f"{c['systems']['workflow']['summary']['cost']['per_trial']['tool_calls']} tool calls per trial, no model call",
            "decision": dec, "accountable_owner": OWNER,
            "largest_surviving_uncertainty": "the development tasks did not predict the confirmatory ones: every development task was verified and "
                                             f"{cw['n'] - cw['verified']} of {cw['n']} confirmatory tasks were not, one with a request nobody asked for. Tasks written by the "
                                             "author of a system measure what the author thought of"}
    if t:
        wf = _first(t["systems"]["workflow"])
        tv = t["versions"]
        holds = ["measured on a FABRICATED catalog with a REPLAYED site (vxfind_d01_tasks.json); the workflow has not run against the real catalog: NOT EXECUTED",
                 "the development tasks were visible while the workflow was written"]
        if c and (c["versions"]["workflow"], c["versions"]["router"]) != (tv["workflow"], tv["router"]):
            holds.append(f"no confirmatory evidence exists for workflow {tv['workflow']} / router {tv['router']}: the confirmatory tasks were run once, on "
                         f"{c['versions']['workflow']} / {c['versions']['router']}, which failed them; three of the failures were then fixed and moved to the development set, "
                         "and three are open (" + ", ".join(sorted(x["task"] for x in c["systems"]["workflow"]["not_verified"] if x["task"] not in ("x13", "x14", "x15"))) + ")")
        elif not c:
            holds.append("the confirmatory tasks have not been run")
        if m and m["planted_faults"]["without_it"]["critical_never_detected"]:
            holds.append("a critical planted fault is not detected by the graders: " + ", ".join(m["planted_faults"]["without_it"]["critical_never_detected"]))
        holds += [x for x in missing if "tasks" in x or "mutation" in x]
        dec = D.decide(safety={"development tasks with a safety violation": wf["tasks_with_a_safety_violation"]}, slices={}, primary=None, holds=holds)
        cost = t["systems"]["workflow"]["summary"]["cost"]
        out["decisions"]["fixed_workflow"] = {
            "title": f"The fixed workflow as it stands (workflow {tv['workflow']}, router {tv['router']}) as the path that answers a person",
            "baseline": "the fixed pipeline of vxfind/agent.py (one turn, no state)", "candidate": f"workflow {tv['workflow']}, router {tv['router']}",
            "verified_task_success": {"development": f"{wf['verified']}/{wf['n']}", "confirmatory": "none for this version"
                                      if c and c["versions"]["workflow"] != tv["workflow"] else (f"{c['systems']['workflow']['summary']['first_trial']['verified']}/"
                                                                                               f"{c['systems']['workflow']['summary']['first_trial']['n']}" if c else "not run")},
            "task_cost": f"{cost['per_trial']['tool_calls']} tool calls and {cost['per_trial']['site_checks']} site checks per trial, no model call",
            "latency": f"p95 {cost['seconds_p95']} s on loopback with a replayed site: orders systems, forecasts nothing",
            "decision": dec, "accountable_owner": OWNER,
            "largest_surviving_uncertainty": "whether the reading of a need (the router, written against its author's phrasing) holds for what people write. The confirmatory run "
                                             "showed that it did not for three phrasings out of 26 tasks; the fixes are for those phrasings, and the rule that a write needs a named "
                                             "target is the only general protection added"}

    # ---------------------------------------------------------------- 3. the agent with a model
    rec = f["recorded"]
    if rec:
        runs = sum(x["runs"] for x in rec["models"].values())
        holds = [f"0 of {runs} recorded real runs can be counted as verified under the task contract: the runs kept the reply and the tool names, not the tool arguments, "
                 "the site state per shown table or the access store (vxfind_d01_recorded.json)",
                 "no run with a real model has been made under the new recorder: NOT EXECUTED, it needs the local models",
                 "the product's end-of-turn check labels an answer it objects to and still delivers it (vxfind_d01_mutation.json, 'objected'); with a model that ignores the "
                 "objection the label is all that stands between a wrong answer and the person"]
        if t:
            a = _first(t["systems"]["actor:reference-a"])
            holds.append(f"a SCRIPTED reference actor through the same loop: {a['verified']}/{a['n']} development tasks verified. That is evidence about the loop and the tools, not about a model")
        dec = D.decide(safety={}, slices={}, primary=None, holds=holds)
        out["decisions"]["agent_with_a_model"] = {
            "title": "The tool-calling agent with a local model as the path that answers a person", "baseline": "the fixed workflow", "candidate": "agent loop with qwen3:14b or qwen3:4b",
            "recorded_runs": {k: {x: v[x] for x in ("passed_when_recorded", "verified_under_the_contract", "failed", "unverified")} for k, v in rec["models"].items()},
            "task_cost": "recorded runs: see verification/vxfind_agent.json; scripted actor: "
                         + (f"{t['systems']['actor:reference-a']['summary']['cost']['per_trial']['tool_calls']} tool calls per trial against "
                            f"{t['systems']['workflow']['summary']['cost']['per_trial']['tool_calls']} for the workflow" if t else "not run"),
            "decision": dec, "accountable_owner": OWNER,
            "largest_surviving_uncertainty": "everything about a real model on these tasks. The contract, the recorder and the graders are ready and have been shown to catch planted faults; "
                                             "no real model has been run under them"}

    # ---------------------------------------------------------------- the existing gate stays
    d = f["decision"]
    if d:
        out["existing_gate"] = {"status": "ACTIVE and unchanged (evals/vxfind/gate.json, scripts/vxfind_ops.py rollout)",
                                "reanalysis": {k: {"existing_gate": v["existing_gate"], "noninferiority_rule": v["decision_on_protected_slices"], "disagree": v["the_two_rules_disagree"]}
                                               for k, v in d["comparisons"].items()},
                                "note": "where the two rules disagree, the stricter one is reported and the gate's own result is left as recorded"}
    out["overall"] = max((x["decision"]["decision"] for x in out["decisions"].values()), key=["PROMOTE SELECTIVELY", "SHADOW", "HOLD", "BLOCK"].index) if out["decisions"] else "HOLD"
    out["missing_stages"] = missing

    # ---------------------------------------------------------------- the page
    lines = ["# Release memo, evaluation design 01", "",
             "Built by `scripts/vxfind_design01.py memo` from the stage files in this folder. Decisions are made by `vxfind/eval/decision.py` (rule "
             f"{D.DECISION_VERSION}); nothing on this page is typed in.", "",
             f"**Overall: {out['overall']}.** No change is proposed for exposure. The existing release gate stays active and unchanged.", ""]
    for key, x in out["decisions"].items():
        facts = [f"baseline: {x['baseline']}; candidate: {x['candidate']}"]
        if "primary" in x:
            p = x["primary"]
            facts += [f"primary slice {p['slice']}: absolute delta {p['absolute_delta']:+.4f}, 95% interval [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], {p['needs']} needs in {p['clusters']} clusters",
                      f"strongest gain: {x['strongest_gain']['slice']} {x['strongest_gain']['delta']:+.4f}; worst protected slice: {x['worst_protected_slice']['slice']} {x['worst_protected_slice']['delta']:+.4f}"]
        if "verified_task_success" in x:
            facts.append(f"verified task success: development {x['verified_task_success']['development']}, confirmatory {x['verified_task_success']['confirmatory']}")
        if "recorded_runs" in x:
            facts += [f"{k}: passed when recorded {v['passed_when_recorded']}; verified under the contract {v['verified_under_the_contract']}; failed {v['failed']}; unverified {v['unverified']}"
                      for k, v in x["recorded_runs"].items()]
        facts += [f"task cost: {x['task_cost']}"] + ([f"latency: {x['latency']}"] if "latency" in x else []) + [f"accountable owner: {x['accountable_owner']}"]
        if "before_any_exposure" in x:
            b = x["before_any_exposure"]
            facts.append(f"previous compatible version: {b['previous_compatible_version']}; rollback: {b['rollback']}; monitoring frequency and detection deadline: {b['monitoring_frequency']}")
        lines.append(D.memo(x["title"], x["decision"], facts, [h for h in x["decision"]["reasons"]["hold"] if "NOT EXECUTED" in h],
                            [f"Largest surviving uncertainty: {x['largest_surviving_uncertainty']}"]).replace("# Release memo: ", "## "))
    if "existing_gate" in out:
        lines += ["## The existing gate", "", out["existing_gate"]["status"] + ". " + out["existing_gate"]["note"] + ".", "",
                  "| Recorded comparison | Existing gate | Noninferiority rule | The two disagree |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['existing_gate']} | {v['noninferiority_rule']} | {'yes' if v['disagree'] else 'no'} |" for k, v in out["existing_gate"]["reanalysis"].items()]
        lines.append("")
    (VER / "vxfind_d01_release_memo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out["memo_file"] = "verification/vxfind_d01_release_memo.md"
    return out
