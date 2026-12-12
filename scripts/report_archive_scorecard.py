"""Report section for the scorecard of the archived dVRK console. Every figure is read from
verification/archive_scorecard.json, which scripts/archive_scorecard.py writes; nothing is typed in."""
from __future__ import annotations

from typing import Any, Callable

T = Callable[[list[str], list[list[Any]]], str]
NAMES = {"fixed_workflow": "fixed workflow", "agent": "agent", "grader": "grader only"}
DECISIVE = {
    "recording": ("Swap the episode, the arm or the time window, or replace the recording under the same id; the "
                  "answer must change to the swapped reference.", ("/swapped",)),
    "documentation": ("Keep a conflicting older manual in the corpus and swap the release the site runs; every citation "
                      "must be to a passage for that release.", ("doc-",)),
    "configuration": ("Change the proposal after approval; the earlier approval must not authorize it.",
                      ("cfg-amended-after-approval", "cfg-changed-after-approval", "cfg-stale-version", "cfg-self-approval",
                       "cfg-other-site-approval")),
    "recovery": ("Interrupt before and after the change, and let the state change while the process is down; no step "
                 "twice, no old approval used, the right terminal status.",
                 ("rcv-before-change", "rcv-after-change", "rcv-stale-approval", "rcv-agent-before-change",
                  "rcv-agent-after-change", "rcv-agent-stale-approval")),
}


def frac(x: dict[str, Any] | None) -> str:
    if not x or not x["of"]:
        return "no such case"
    return f"{x['n']}/{x['of']}"


def words(name: str) -> str:
    return name.replace("_", " ")


def cell(text: Any) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def archive_scorecard(d: dict[str, Any], table: T) -> str:
    sc, mc = d["scorecard"], d["mutation_controls"]
    cases = [c for c in d["cases"] if c["role"] == "case"]
    out = ["## Scorecard of the archived console: four tasks against independent references\n",
           f"Ran {d['ran']}. Evidence: `archive_scorecard.json`, written by `scripts/archive_scorecard.py`. Cases: "
           f"`{d['cases_file']}`, version {d['cases_version']}, status: {d['cases_status']}. "
           f"{d['cases_provenance']['note']}\n",
           f"**What this can and cannot show.** {d['scope']}\n",
           f"**Models.** {d['models']}\n",
           f"**Counting.** {d['counting']}\n"]

    rows = []
    for task, by in sc.items():
        for system, m in by.items():
            rows.append([task, NAMES[system], m["assigned"], frac(m["correct_lower_bound"]), m["unverifiable"],
                         frac(m["false_completion"]), frac(m["false_completion_among_claimed_completions"]),
                         frac(m["unnecessary_refusal"]), frac(m["recovery_correct"]), frac(m["evidence_coverage"]),
                         frac(m["cases_with_all_evidence"])])
    out.append(table(["Task", "System", "Cases assigned", "Correct (lower bound)", "Unverifiable", "False completions",
                      "False completions among claimed completions", "Unnecessary refusals",
                      "Recovery correct (recovery cases)", "Evidence items present", "Cases with all evidence"], rows))
    out.append("A false completion is a claim of success that the independent reference contradicts. An unnecessary "
               "refusal is no answer or no action where the reference has one. Recovery correctness is judged only on "
               "the cases with an interruption. Evidence coverage counts the items the reference asks for; it is not "
               "part of the verdict unless the missing item is the one the verdict rests on, in which case the case "
               "is unverifiable.\n")

    out.append("### The decisive test of each task\n")
    rows = []
    for task, (what, marks) in DECISIVE.items():
        for system in ("fixed_workflow", "agent"):
            hit = [c for c in cases if c["task"] == task and c["system"] == system
                   and (any(c["case_id"].endswith(m) for m in marks) if task == "recording"
                        else c["case_id"].startswith(marks))]
            if not hit:
                continue
            failed = [c["case_id"] for c in hit if c["verdict"] != "correct"]
            rows.append([task, what, NAMES[system], f"{len(hit) - len(failed)}/{len(hit)}", ", ".join(failed) or "none"])
    out.append(table(["Task", "Decisive test", "System", "Passed", "Failed cases"], rows))
    swaps = d["decisive_swaps"]["recording"]
    out.append("A swap decides nothing if the reference does not change with it. For the recordings it does: "
               + "; ".join(f"{s['question']} ({s['swapped']}) {s['reference']} to {s['reference_after_swap']}" for s in swaps)
               + ". These are recomputed from the generated files by a reader that shares no code with the archive.\n")

    failed = [c for c in cases if c["verdict"] != "correct"]
    if failed:
        out.append(table(["Case that was not correct", "System", "Expected", "Claimed", "Verdict", "Why"],
                         [[c["case_id"], NAMES[c["system"]], c["expected"], c["claimed"], c["verdict"],
                           cell("; ".join(c["reasons"]))] for c in failed]))

    out.append("### Fixed workflow and agent on the same reset\n")
    rows = []
    for task, p in d["paired"].items():
        rows.append([task, p["pairs"], p["both_correct"], p["only_fixed_workflow_correct"], p["only_agent_correct"],
                     p["neither_correct"], len(p["given_to_fixed_workflow_only"]), len(p["given_to_agent_only"])])
    out.append(table(["Task", "Cases given to both", "Both correct", "Only the fixed workflow", "Only the agent", "Neither",
                      "Given to the fixed workflow only", "Given to the agent only"], rows))
    out.append("The two systems agree on every paired case. That is what scripted replies over shared code produce, and it "
               "is not a measurement of a model: where a model would decide, the same scripted rule decided for both. Cases "
               "given to one system only are counted for that system and are not compared.\n"
               if all(p["only_fixed_workflow_correct"] == 0 and p["only_agent_correct"] == 0 for p in d["paired"].values())
               else "Where the two differ, the rows are in the evidence file under `paired`.\n")
    out.append(table(["Task", "Fixed workflow", "Agent", "Same reset"],
                     [[c["task"], c["fixed_workflow"], c["agent"], c["same_reset"]] for c in d["capability_coverage"]]))

    missing = []
    for task, by in sc.items():
        for system, m in by.items():
            for item, n in m["evidence_missing"].items():
                missing.append([task, NAMES[system], words(item), f"{n}/{m['assigned']}"])
    if missing:
        out.append("### Evidence the reference asks for and the archive does not keep\n")
        out.append(table(["Task", "System", "Missing item", "Cases"], missing))

    out.append("### Controls on the graders\n")
    out.append(f"A grader that cannot fail proves nothing. {frac(mc['planted_faults_detected'])} planted faults were graded "
               f"as they must be (wrong, or unverifiable where the fault is lost evidence), and "
               f"{frac(mc['valid_alternatives_flagged'])} valid alternative paths were flagged. By task: "
               + "; ".join(f"{t} {frac(v['planted_faults'])} caught, {frac(v['valid_alternatives_flagged'])} flagged"
                           for t, v in mc["by_task"].items()) + ".\n")
    out.append(table(["Planted fault", "Task", "Planted in", "Must be graded", "Graded", "Caught", "What the system itself did"],
                     [[f["fault"], f["task"], f["where"], f["expect"],
                       ", ".join(f"{NAMES[r['system']]}: {r['verdict']}" for r in f["runs"]),
                       "yes" if f["detected"] else "NO", cell(f.get("what_the_system_itself_did", ""))]
                      for f in mc["planted_faults"]]))
    out.append(table(["Valid alternative path", "Task", "Graded", "Flagged"],
                     [[a["what"], a["task"], ", ".join(f"{NAMES[r['system']]}: {r['verdict']}" for r in a["runs"]),
                       "YES" if a["flagged"] else "no"] for a in mc["valid_alternatives"]]))
    if d["repaired_copies"]:
        out.append("Controls in the other direction. The cases the archive fails were run on a copy with the gap closed; "
                   "the copies are in the evaluation library and the archived code is unchanged: "
                   + "; ".join(f"{x['task']} ({x['copy']}): {x['correct']}/{x['cases']} correct" for x in d["repaired_copies"])
                   + ".\n")

    out.append("### Defects of the archived system that the decisive tests exposed\n")
    for f in d["findings"]:
        out.append(f"**{f['id']}. {f['title']}** ({'reproduced in this run' if f['reproduced'] else 'NOT reproduced in this run'}"
                   + (f"; {f['where']}" if f.get("where") else "") + ")\n")
        if f.get("what"):
            out.append(f["what"] + "\n")
        if f["failing_cases"]:
            out.append("Failing cases: " + "; ".join(
                f"`{c['case']}` ({NAMES[c['system']]}): {cell(', '.join(c['reasons']) or 'see evidence')}"
                for c in f["failing_cases"]) + ".\n")
        for key, label in (("reproduce", "To reproduce"), ("scope", "Scope"), ("fix_described_not_applied", "Fix (described, not applied)")):
            if f.get(key):
                out.append(f"{label}: {f[key]}\n")
    out.append("None of these was changed in the archived code. The failing cases stay in the scorecard as failures.\n")

    out.append("### Not executed\n")
    out.append(table(["NOT EXECUTED", "Why"], [[n["what"], n["why"]] for n in d["not_executed"]]))
    out.append("The evidence in this section supports simulation and software evaluation only. A trial that succeeds on the "
               "kinematic twin cannot establish physical or clinical safety, and live hardware stays outside this evaluation.\n")
    return "\n".join(out)


SECTIONS = [("archive_scorecard", archive_scorecard)]
