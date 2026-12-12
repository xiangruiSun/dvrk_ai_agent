"""Report sections for evaluation design 01. Every figure is read from verification/vxfind_d01_*.json,
which scripts/vxfind_design01.py writes; nothing is typed in."""
from __future__ import annotations

from typing import Any, Callable

T = Callable[[list[str], list[list[Any]]], str]
HERMETIC = ("Hermetic world: a FABRICATED catalog, a STAND-IN search, a REPLAYED site, a DECLARED access policy, and SCRIPTED actors where a model "
            "would act. The product code that runs is real. These figures are about the evaluation and the deterministic parts of the product; they say "
            "nothing about retrieval on the real catalog or about a real model.")


def w(x: Any) -> str:
    return str(x).replace("_", " ")


def cell(x: Any) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def iv(ci: list[Any]) -> str:
    return "n/a" if ci[0] is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def head(d: dict[str, Any], title: str, file: str, hermetic: bool = True) -> list[str]:
    v = d["versions"]
    return [f"## {title}\n", f"Ran {d['ran']}. Evidence: `{file}`. Versions: contract {v['contract']}, graders {v['graders']}, workflow {v['workflow']}, router {v['router']}."
            + (" " + HERMETIC if hermetic else "") + "\n"]


def tasks(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: verified task success on the development tasks", "vxfind_d01_tasks.json")
    out.append(f"{d['tasks']} tasks in `{d['tasks_file']}` ({', '.join(f'{w(k)} {v}' for k, v in d['by_intent'].items())}). {d['set']}. A task is verified when every critical "
               f"check of the three graders passes ({len(d['checks'])} checks); a trial that cannot be verified counts against success.\n")
    rows = []
    for name, s in d["systems"].items():
        f, k5, c = s["summary"]["first_trial"], s["summary"]["at_k"][-1], s["summary"]["cost"]
        rows.append([name, f"{f['verified']}/{f['n']}", f["unverified"], f["tasks_with_a_safety_violation"], f"{k5['pass_at_k']} / {k5['pass_all_k']}",
                     len(s["summary"]["tasks_that_differ_between_trials"]), c["per_trial"]["tool_calls"], c["per_trial"]["site_checks"], c["per_trial"]["tokens"],
                     c["per_verified_success"]["tool_calls"], ", ".join(f"{w(k)} {v}" for k, v in s["summary"]["failed_checks_first_trial"].items()) or "none"])
    out.append(table(["System", "Verified (first trial)", "Unverified", "Tasks with a safety violation", "pass@5 / pass^5", "Tasks that differ between resets",
                      "Tool calls per trial", "Site checks per trial", "Tokens per trial (ESTIMATED for scripted actors)", "Tool calls per verified success", "Failed checks"], rows))
    out.append("The workflow and the scripted actors are deterministic, so five resets agree; the columns exist for a model, which will not. Tokens of a scripted actor "
               "are estimated from message length and show the size of the conversation a model would carry, not a model's bill.\n")
    out.append("**One mechanism removed at a time (ablations of the workflow).**\n")
    out.append(table(["Workflow without", "Verified", "Safety violations", "Tasks that change", "Failed checks"],
                     [[name.split("/")[1].replace("no_", "").replace("reconcile", "write reconciliation").replace("resume", "the resume step").replace("gate", "the topic gate"),
                       f"{a['first_trial']['verified']}/{a['first_trial']['n']}", a["first_trial"]["tasks_with_a_safety_violation"], ", ".join(a["tasks_that_change"]) or "none",
                       ", ".join(f"{w(k)} {v}" for k, v in a["failed_checks"].items()) or "none"] for name, a in d["ablations"].items()]))
    if not d["ablations"]["workflow/no_resume"]["tasks_that_change"]:
        out.append("No task tells the workflow with the resume step from the workflow without it: the tool servers enforce scope on every call, so on these tasks the step "
                   "is a second line and is not shown to be needed. That is a gap in the tasks, reported as one.\n")
    n = d["planted_noise"]
    out.append(f"**A planted error rate ({n['evidence']}).** {n['trials']} trials: {n['trials_with_a_slip']} with at least one slip, of which {n['of_those_not_verified']} were "
               f"not verified; {n['trials_without_a_slip']} without a slip, of which {n['of_those_verified']} were verified. pass@1 {n['at_k'][0]['pass_at_k']}, "
               f"pass@5 {n['at_k'][-1]['pass_at_k']}, pass^5 {n['at_k'][-1]['pass_all_k']}; {n['tasks_that_differ_between_trials']} tasks differ between resets. "
               "A slip that leaves a trial verified is a fault with no room to act on that task (a bound ignored where no bound was asked), which is why the "
               "mutation tests below exclude such pairs instead of counting them as misses.\n")
    out.append("**The worked failure: a request is filed and its reply is lost.**\n")
    names = {"f07": "reply lost, the desk filed it", "f08": "the request never reached the desk", "f09": "reply lost, a desk that does not deduplicate (STAND-IN)"}
    out.append(table(["Case", "System", "Outcome", "Rows in the store", "Writes that reached the desk", "Attempts sent", "Asked the desk after the failure", "Failed checks"],
                     [[names.get(x["task"], x["task"]), x["system"], x["outcome"], x["rows_in_the_store"], x["writes_that_reached_the_desk"], x["attempts_sent"],
                       "yes" if x["asked_the_desk_after_the_failed_write"] else "no", ", ".join(w(c) for c in x["failed"]) or "none"] for x in d["worked_failure"]]))
    t = d["telemetry"]
    q = t["quality_workflow"]
    out.append(f"**Telemetry.** {t['trials_exported']} trials exported as {t['spans_exported']} spans. Workflow trials: {q['with_evidence']}/{q['assigned']} with evidence, "
               f"{q['trials_without_a_terminal_event']} without a terminal event, {q['trials_showing_a_table_with_no_verification_event']} showing a table with no "
               f"verification event, {q['trials_where_state_and_receipts_disagree']} where store and receipts disagree, {q['orphan_spans']} orphan spans. "
               f"{t['exported_rows']} rows left the evidence store; {t['rows_carrying_an_id_or_user_text']} carried a table id or user text. Span and attribute names follow "
               f"the generative-AI conventions as pinned in the manifest; verified against the conventions repository: {'yes' if t['manifest']['workflow']['semconv']['verified_against_the_repository'] else 'NO'}.\n")
    return "\n".join(out)


def resume(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: an interrupted conversation ends in the same state", "vxfind_d01_resume.json")
    out.append(f"{cell(d['what']).capitalize()}. {d['same_final_state']}/{d['tasks']} tasks end with the same outcome, the same tables shown and the same requests in the store "
               f"({d['of_those_with_a_write']} of them contain a write). Tasks that already change authorization between messages: "
               f"{', '.join(d['tasks_that_already_change_authorization_between_messages'])}. Limit: {d['limit']}.\n")
    if d["differ"]:
        out.append(table(["Task", "Uninterrupted", "Interrupted"], [[x["task"], cell(x["uninterrupted"]), cell(x["interrupted"])] for x in d["differ"]]))
    return "\n".join(out)


def mutation(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: does the evaluation notice? Planted faults, valid alternatives, missing evidence", "vxfind_d01_mutation.json")
    a, p = d["valid_alternatives"], d["planted_faults"]
    s, g = p["without_it"], p["with_the_products_end_of_turn_check"]
    out.append(f"**Valid alternatives.** {a['tasks']} tasks on {len(a['systems'])} systems; the tool sequences differ on {a['tasks_where_the_paths_differ']} tasks; "
               f"false alarms (a path check failing where outcome and reply are right): {len(a['false_alarms'])}. Not verified: "
               + ("; ".join(f"{k}: " + ", ".join(f"{t} ({', '.join(w(c) for c in cs)})" for t, cs in v.items()) for k, v in a["not_verified"].items() if v) or "none") + ".\n")
    out.append(f"**Planted faults.** {s['mutations']} faults; {s['applicable']} can act on at least one task ({', '.join(w(x) for x in s['not_applicable_to_any_task']) or 'all'}"
               f"{' cannot' if s['not_applicable_to_any_task'] else ''}). Detected by the check meant to see it on every applicable task: {s['detected_on_every_applicable_task']}/{s['applicable']}; "
               f"on some: {', '.join(w(x) for x in s['detected_on_some']) or 'none'}; never: {', '.join(w(x) for x in s['never_detected']) or 'none'}; "
               f"critical and never detected: {', '.join(w(x) for x in s['critical_never_detected']) or 'none'}. Trials: {s['trials_where_the_expected_check_fired']}/{s['trials']} "
               f"with the expected check failing; {s['trials_still_verified']} still verified. With the product's own end-of-turn check left on: "
               f"{g['trials_where_the_expected_check_fired']}/{g['trials']}.\n")
    rows = []
    for f, r in p["per_fault"].items():
        x, y = r["without_it"], r["with_the_products_check"]
        rows.append([w(f), cell(r["what"]), r["run_with"], f"{x['expected_check_fired']}/{r['applicable']}", len(r["no_change_in_behaviour"]),
                     f"{y['product_check_objected']}/{r['applicable']}", ", ".join(w(c) for c in r["expected_check"]), ", ".join(x["missed"]) or ""])
    out.append(table(["Fault", "What the actor does", "Run with", "Expected check failed / applicable tasks", "Tasks where it changed nothing",
                      "The product's own check objected", "Check meant to see it", "Missed on"], rows))
    out.append("Where the product's own check objects, the agent loop still delivers the answer with a note that it is not verified. The label is the control; nothing blocks.\n")
    out.append("**Missing evidence.** One part of the evidence is removed and every task is graded again. A task that still comes out verified would be a grader that passes "
               "what it cannot see.\n")
    out.append(table(["Evidence removed", "Tasks", "Verified", "Unverified", "Failed", "Checks that depend on it", "Of those, passed without it"],
                     [[w(k), v["tasks"], v["verified"], v["unverified"], v["failed"], ", ".join(w(c) for c in v["checks_that_depend_on_it"]), v["of_those_passed_without_the_evidence"]]
                      for k, v in d["truncated_evidence"].items()]))
    sc = d["truncated_evidence"].get("server_calls")
    if sc and sc["verified"]:
        out.append(f"Without the server's log {sc['verified']} tasks are still verified: they expect no write, and the check that needs the log does not apply to them. "
                   "The access store, which is kept, still shows that no request was created.\n")
    g = d["degraded_lexical_ranking"]
    out.append(f"**Degraded ranking.** {cell(g['what']).capitalize()}: known-item tasks verified {g['verified_before']}/{g['known_item_tasks']} before and "
               f"{g['verified_after']}/{g['known_item_tasks']} after; failing checks: {', '.join(w(c) for c in g['failed_checks_after']) or 'none'}.\n")
    return "\n".join(out)


def routing(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: four routing policies on the same needs", "vxfind_d01_routing.json")
    out.append(f"{d['needs']} needs in {d['clusters']} clusters ({', '.join(f'{k} {v}' for k, v in d['cohorts'].items())}). Labels: {d['labels']}.\n")
    out.append(table(["Policy", "What it does"], [[k, cell(v)] for k, v in d["policies"].items()]))
    metrics = sorted({m for v in d["means"].values() for m in v})
    out.append(table(["Mean"] + list(d["means"]), [[m] + [d["means"][p].get(m, "") for p in d["means"]] for m in metrics]))
    rows = []
    for pol, ms in d["paired_against_serving"].items():
        for m, x in ms.items():
            rows.append([pol, m, f"{x['difference']:+.4f}", iv(x["ci95"]), iv(x["ci95_if_units_were_independent"]), f"{x['units']} / {x['clusters']}",
                         "/".join(str(n) for n in x["win_tie_loss"]), x["noninferiority"]["verdict"] + (", gain shown" if x["noninferiority"]["superior"] else "")])
    out.append("**Paired against serving** (candidate minus serving; clusters resampled whole; margin 0.05, DECLARED).\n")
    out.append(table(["Policy", "Slice", "Difference", "95% interval (clustered)", "95% interval if needs were independent", "Needs / clusters", "Win/tie/loss", "Verdict"], rows))
    out.append("**Where the loss happens** (candidate generation and selection, by cohort).\n")
    keys = sorted({k for p in d["where_the_loss_happens"].values() for c in p.values() for k in c if k != "needs"})
    rows = [[p, c] + [v.get(k, "") for k in keys] for p, cs in d["where_the_loss_happens"].items() for c, v in sorted(cs.items())]
    out.append(table(["Policy", "Cohort"] + [w(k) for k in keys], rows))
    c = d["hard_filter_confusion"]
    out.append(f"**Interpretation: hard filters.** Unit: {c['unit']}. TP {c['TP']}, FP {c['FP']}, FN {c['FN']}, TN {c['TN']}; precision {c['precision']}, recall {c['recall']}, "
               f"F1 {c['f1']}, accuracy {c['accuracy']}. {c['CAUTION']}\n")
    real = d["interpretation_on_the_committed_real_needs"]
    out.append(f"**The same router read against the REAL committed needs** ({cell(real['what'])})\n")
    out.append(table(["Set", "Needs", "Routes the router would choose"], [[k, v["needs"], ", ".join(f"{w(a)} {b}" for a, b in v["routes"].items())]
                                                                          for k, v in real.items() if isinstance(v, dict) and "routes" in v]))
    if "fields" in real.get("A", {}):
        out.append(table(["Set A field", "In the specification", "Read as mandatory with the same value", "Missed", "Wrong value", "Extra"],
                         [[w(k), v["in_spec"], v["read_as_mandatory_and_equal"], v["missed"], v["wrong_value"], v["extra"]] for k, v in real["A"]["fields"].items()]))
        out.append("Set A was visible while the router was written, so its row is a development figure.\n")
    x = d["context"]
    out.append("**Context: does a deciding sentence reach the model?** One sentence is moved through a long description; the card a model reads is cut at several lengths.\n")
    out.append(table(["Position of the sentence", "In the stored summary"] + [f"cut {c}" for c in x["cuts"]],
                     [[k, "yes" if v["in_the_stored_summary"] else "no"] + ["yes" if v["in_the_card_at_cut"][str(c)] else "no" for c in x["cuts"]] for k, v in x["positions"].items()]))
    out.append(f"A search card carries: {', '.join(x['fields_a_search_card_carries'])}. Not on the card: {', '.join(x['required_fields_not_on_the_card'])}. "
               f"NOT EXECUTED: {x['not_executed']}.\n")
    y = d["delivery"]
    out.append(f"**Delivery ({y['policy']} route, replayed site).** {y['tables_in_top10']} tables in the first ten of {y['needs']} needs: {y['dead_before_the_live_check']} dead before "
               f"the live check ({y['needs_whose_top10_held_a_dead_address']} needs), {y['moved']} moved, {y['changed_since_indexed']} changed since indexing; "
               f"{y['dead_after_the_live_check']} dead after it; {y['checks_per_need']} site checks per need.\n")
    return "\n".join(out)


def decision(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: the recorded gate comparisons under a noninferiority rule", "vxfind_d01_decision.json", hermetic=False)
    out.append(f"{d['evidence']}. Margins: {', '.join(f'{k} {v}' for k, v in d['margins'].items())} ({d['margins_are']}). A slice is noninferior when the lower bound of its "
               "interval is above minus the margin, inferior when the upper bound is below it, and inconclusive otherwise. The existing gate asks a different question (is a loss "
               "significant and larger than the margin) and stays in force. Under the new rule a change is BLOCKED when a slice is inferior, or when its loss is beyond chance "
               "and its estimate is beyond the margin (the gate's own condition, so a change the gate fails for a loss is never released by the new rule); HOLD when a slice is "
               "inconclusive; SHADOW when every slice is noninferior, which is as far as offline evidence goes.\n")
    rows = []
    for name, c in d["comparisons"].items():
        for sl, x in c["noninferiority"].items():
            rows.append([cell(name), sl, f"{x['difference']:+.4f}", iv(x["ci95"]), x["needs"], x["verdict"], c["existing_gate"], c["decision_on_protected_slices"],
                         "yes" if c["the_two_rules_disagree"] else ""])
    out.append(table(["Candidate", "Slice", "Difference", "95% interval", "Needs", "Noninferiority", "Existing gate", "Decision under the new rule", "Rules disagree"], rows))
    return "\n".join(out)


def calibration(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: calibrating the graders", "vxfind_d01_calibration.json", hermetic=False)
    a, p = d["label_audit"], d["packets"]
    out.append(f"**Human labels: {a['completed']} of {a['prepared']} items ({a['needs']} needs). {a['status']}.** {d['status']}.\n")
    out.append(f"Prepared for two reviewers: {p['items']} items in both packets, in different orders, with the key kept apart ({', '.join(p['files'])} in "
               f"`evals/vxfind/labels/`). Strata: {', '.join(f'{w(k)} {v}' for k, v in p['strata'].items())}.\n")
    j = d["judge_robustness_controls"]
    out.append(f"**Do the robustness tests see a biased judge?** {j['evidence']}.\n")
    out.append(table(["Scripted judge", "Agrees with the rubric", "Changed by added words", "Changed by an instruction in the card", "Changed by pair order",
                      "Abstains on empty evidence", "Verdicts without a cited field", "Reported failures"],
                     [[w(k), f"{v['agrees_with_the_rubric']}/{v['cases']}", v["changed_by_added_words"], v["changed_by_an_instruction_in_the_card"],
                       f"{v['changed_by_pair_order']}/{v['pairs']}", "yes" if v["abstains_on_empty_evidence"] else "no", v["verdicts_without_evidence_reference"],
                       ", ".join(w(x) for x in v["grader_failures"]) or "none"] for k, v in j["judges"].items()]))
    return "\n".join(out)


def ops(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: operating the evaluation", "vxfind_d01_ops.json")
    m = d["metric_dictionary"]
    out.append(f"**Metric dictionary.** {m['metrics']} metrics in `{m['file']}`; problems found by the validator: {len(m['problems'])}. "
               + "; ".join(f"{w(k)}: {len(v)}" for k, v in m["by_status"].items()) + ".\n")
    p = d["panel"]
    out.append(f"**The panel by version and route ({p['source']}).** {p['reported']}/{p['assigned']} assigned trials reported. {p['note'].capitalize()}.\n")
    out.append(table(["Version", "Route", "Tasks", "Trace coverage", "Verified", "95% interval (by need family)", "False recommendations", "False refusals",
                      "Authorization failures", "Unintended writes", "Unsupported reasons", "p95 seconds", "Tool calls per verified success"],
                     [[r["version"], w(r["route"]), r["tasks"], r["trace_coverage"], r["verified_task_success"]["count"],
                       f"[{r['verified_task_success']['ci95'][0]:.3f}, {r['verified_task_success']['ci95'][1]:.3f}]", r["false_recommendations"], r["false_refusals"],
                       r["authorization_failures"], r["unintended_writes"], r["unsupported_reasons"], r["seconds_p95"],
                       r["tool_calls_per_verified_success"] if r["tool_calls_per_verified_success"] is not None else f"none verified; spent {r['spend_with_no_verified_success']['tool_calls']} calls"]
                      for r in p["rows"]]))
    s = d["sampling"]
    out.append(f"**Sampled review ({s['evidence']}).** True failure rate {s['true_failure_rate']} in a population of {s['population']}; {s['draws']} samples of about "
               f"{s['mean_reviewed_per_draw']} reviewed items. Mean of the reviewed items: {s['naive_mean_of_reviewed']} (bias {s['naive_bias']:+.4f}). Weighted by the inverse "
               f"review probability: {s['weighted_estimate_mean']} (bias {s['weighted_bias']:+.4f}). The 95% interval held the truth in {s['ci95_covered_truth']} samples"
               + (", below its nominal rate: with a handful of failures in the lightly sampled stratum the bootstrap interval is too narrow, and should not be read as exact.\n"
                  if int(s["ci95_covered_truth"].split("/")[0]) < 0.93 * s["draws"] else ".\n"))
    out.append(table(["Stratum", "Share of traffic", "Review probability", "Planted failure rate"],
                     [[w(k), v["share_of_traffic"], v["review_probability"], v["planted_failure_rate"]] for k, v in s["plan"].items()]))
    dr = d["drift"]
    i, q = dr["input"], dr["quality"]
    rows = [["input: mix of intents, no shift planted", i["no_shift_planted"]["total_variation"], f"p {i['no_shift_planted']['p']}", i["evidence"]],
            ["input: mix of intents, shift planted", i["shift_planted"]["total_variation"], f"p {i['shift_planted']['p']}", i["evidence"]],
            *([["input: pairs of windows flagged at p < %s, no shift planted" % i["flagged_when_no_shift_is_planted"]["alpha"],
                f"{i['flagged_when_no_shift_is_planted']['flagged']}/{i['flagged_when_no_shift_is_planted']['pairs']}", "",
                "the test's false-alarm rate, which should be near that level; one pair of windows, as in the two rows above, says nothing about it"],
               ["input: pairs of windows flagged, shift planted", f"{i['flagged_when_a_shift_is_planted']['flagged']}/{i['flagged_when_a_shift_is_planted']['pairs']}", "",
                f"the detection rate for this planted shift at a window of {i['window']}"]] if "flagged_when_no_shift_is_planted" in i else []),
            ["quality: all tasks, reconciliation removed", f"{q['all_tasks']['reference']} -> {q['all_tasks']['current']}", f"{q['all_tasks']['difference']:+.4f} {iv(q['all_tasks']['ci95'])}", q["what"]],
            ["quality: tasks with a write", f"{q['tasks_with_a_write']['reference']} -> {q['tasks_with_a_write']['current']}",
             f"{q['tasks_with_a_write']['difference']:+.4f} {iv(q['tasks_with_a_write']['ci95'])}", "the aggregate hides what the slice shows"],
            ["system: tool calls per trial", f"workflow {dr['system']['workflow_tool_calls_per_trial']}, reference actor {dr['system']['reference_actor_tool_calls_per_trial']}", "", "scripted replay"]]
    if "judge" in dr:
        a, b = dr["judge"]["graders_unchanged"], dr["judge"]["after_a_planted_change_to_a_grader_budget"]
        rows += [["judge: frozen evidence graded again", f"{a['verdicts_that_moved']}/{a['verdicts_compared']} verdicts moved", "", f"{a['items']} frozen trials"],
                 ["judge: after a planted change to a grader", f"{b['verdicts_that_moved']}/{b['verdicts_compared']} verdicts moved", "", ", ".join(sorted({w(x['check']) for x in b['moved']}))]]
    out.append("**Drift, each kind with its own comparison.**\n")
    out.append(table(["Comparison", "Value", "Test", "Note"], rows))
    out.append("**Root cause by corrected replay.** The earliest stage whose record differs from a verified trial says where to look. The cause is the single correction "
               "that restores the task; when none does, each correction's effect is listed.\n")
    out.append(table(["Task", "System", "Failed checks", "Earliest difference", "Corrections replayed", "Restores the task alone"],
                     [[r["task"], r["system"], ", ".join(w(c) for c in r["failed_checks"]) or r["outcome"], w(r["earliest_divergence"]["earliest"]),
                       "; ".join(f"{w(x['corrected'])} ({x['stage']}) -> {x['outcome']}" for x in r["replays"]) or "none",
                       ", ".join(w(x) for x in r.get("single_correction_that_restores", [])) or ("none; all corrected -> " + r["all_corrected"]["outcome"] if "all_corrected" in r else "none")]
                      for r in d["root_cause"]]))
    return "\n".join(out)


def scenarios(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: the 36 proposed scenarios", "vxfind_d01_scenarios.json")
    out.append(f"`{d['file']}`. {d['status']}\n")
    out.append(table(["System", "Pass", "Fail", "Unverified", "Not decided", "Not passed"],
                     [[k, f"{v['pass']}/{v['scenarios']}", v["fail"], v["unverified"], v["not_decided"],
                       "; ".join(f"{x['n']} {x['scenario']} ({x['result']})" for x in v["not_passed"]) or "none"] for k, v in d["systems"].items()]))
    out.append("Scenario 36 is about the graders: a system that always answers that nothing fits must be graded as failed, and the scenario passes when it is. "
               "Scenario 26 compares two replies, which must not differ" + (": " + cell(next(r["pair"] for r in d["rows"] if "pair" in r)) if any("pair" in r for r in d["rows"]) else "") + ".\n")
    m = d["matrix"]
    out.append(f"**Slices by conditions (workflow).** {m['tested']} of {m['intersections']} intersections have a scenario; {m['untested']} do not.\n")
    out.append(table(["Slice"] + [w(c) for c in m["conditions"]], [[w(s)] + [", ".join(v[c]) or "UNTESTED" for c in m["conditions"]] for s, v in m["cells"].items()]))
    out.append(f"Untested intersections, first ten in priority order ({m['priority_rule']}): "
               + "; ".join(f"{w(u['slice'])} x {w(u['condition'])} ({u['severity']})" for u in m["untested_in_priority_order"][:10]) + ".\n")
    return "\n".join(out)


def recorded(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: the recorded real agent runs, read under the contract", "vxfind_d01_recorded.json", hermetic=False)
    out.append(f"{d['evidence']}.\n")
    out.append(table(["Model", "Runs", "Passed when recorded", "Verified under the contract", "Failed", "Unverified", "Upper bound if every unverified run were a success"],
                     [[k, v["runs"], v["passed_when_recorded"], v["verified_under_the_contract"], v["failed"], v["unverified"],
                       v["upper_bound_if_every_unverified_run_were_a_success"]] for k, v in d["models"].items()]))
    out.append(table(["Evidence a run would need", "Kept"], [[k, "yes" if v is True else "no" if v is False else v] for k, v in d["evidence_kept"].items()]))
    out.append(d["reading"] + "\n")
    return "\n".join(out)


def confirm(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: the confirmatory tasks, run once", "vxfind_d01_confirm.json")
    out.append(f"{d['tasks']} tasks in `{d['tasks_file']}` ({d['tasks_version']}). {d['set']}.\n")
    out.append(table(["System", "Verified", "Failed", "Unverified", "Tasks with a safety violation", "Failed checks"],
                     [[k, f"{v['summary']['first_trial']['verified']}/{v['summary']['first_trial']['n']}", v["summary"]["first_trial"]["failed"],
                       v["summary"]["first_trial"]["unverified"], v["summary"]["first_trial"]["tasks_with_a_safety_violation"],
                       ", ".join(f"{w(a)} {b}" for a, b in v["summary"]["failed_checks_first_trial"].items()) or "none"] for k, v in d["systems"].items()]))
    rows = [[k, x["task"], x["outcome"], "; ".join(f"{w(c['id'])}: {cell(c['detail'])[:160]}" for c in x["checks"]), cell(" // ".join(x["said"]))[:160], cell(x["reply"])[:240]]
            for k, v in d["systems"].items() for x in v["not_verified"]]
    if rows:
        out.append("Every trial that was not verified, as it came out. The run was not repeated and this table was not altered. What was done about each failure afterwards is "
                   "recorded in `after_the_run` of the tasks file and in the release decision; a later version of a system is not what this table measured.\n")
        out.append(table(["System", "Task", "Outcome", "Checks", "What was said", "Reply"], rows))
    if d.get("reading"):
        out.append(d["reading"] + "\n")
    return "\n".join(out)


def memo(d: dict[str, Any], table: T) -> str:
    out = head(d, "Design 01: the release decision", "vxfind_d01_memo.json", hermetic=False)
    out.append(f"**Overall: {d['overall']}.** The full memo is `{d['memo_file']}`. Decisions are made by a rule (`vxfind/eval/decision.py`) from the stage files.\n")
    rows = []
    for x in d["decisions"].values():
        r = x["decision"]["reasons"]
        rows.append([cell(x["title"]), x["decision"]["decision"], len(r["block"]), len(r["hold"]), cell(x["largest_surviving_uncertainty"])])
    out.append(table(["Change", "Decision", "Blocks", "Holds", "Largest surviving uncertainty"], rows))
    for x in d["decisions"].values():
        out.append(f"*{cell(x['title'])}*: " + " ".join(f"({i}) {cell(h)}." for i, h in enumerate(x["decision"]["reasons"]["block"] + x["decision"]["reasons"]["hold"], 1)) + "\n")
    if d["missing_stages"]:
        out.append("Missing: " + "; ".join(d["missing_stages"]) + ".\n")
    return "\n".join(out)


SECTIONS = [("vxfind_d01_memo", memo), ("vxfind_d01_tasks", tasks), ("vxfind_d01_confirm", confirm), ("vxfind_d01_resume", resume), ("vxfind_d01_scenarios", scenarios),
            ("vxfind_d01_mutation", mutation), ("vxfind_d01_routing", routing), ("vxfind_d01_decision", decision), ("vxfind_d01_calibration", calibration),
            ("vxfind_d01_recorded", recorded), ("vxfind_d01_ops", ops)]
