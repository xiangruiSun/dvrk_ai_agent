"""Run the scorecard of the archived dVRK console and write its evidence.

    python scripts/archive_scorecard.py      ->  verification/archive_scorecard.json

Four tasks (recording questions, documentation answers, configuration proposals, checkpoint
recovery), a fixed workflow and the agent on the same reset, and the controls on the graders.
The cases are in evals/archive/scorecard_cases.json; they are made up and unreviewed. Every model
reply is scripted and the arm is the kinematic twin: this is simulation and software only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vxagent.evals import archive_scorecard as sc                           # noqa: E402

OUT = ROOT / "verification" / "archive_scorecard.json"


def frac(x: dict[str, Any]) -> str:
    return f"{x['n']}/{x['of']}" if x["of"] else "none"


def summary(d: dict[str, Any]) -> str:
    lines = [f"Archived console scorecard, ran {d['ran']}. Cases: {d['cases_file']} ({d['cases_status']}).",
             "Models: scripted. Scope: simulation and software only.", "",
             f"{'task':14s} {'system':15s} {'assigned':>8s} {'correct':>8s} {'unverif.':>8s} {'false compl.':>12s} "
             f"{'unnec. refusal':>14s} {'recovery':>9s} {'evidence':>9s}"]
    for task, by in d["scorecard"].items():
        for system, m in by.items():
            lines.append(f"{task:14s} {system:15s} {m['assigned']:8d} {m['correct']:8d} {m['unverifiable']:8d} "
                         f"{frac(m['false_completion']):>12s} {frac(m['unnecessary_refusal']):>14s} "
                         f"{frac(m['recovery_correct']):>9s} {frac(m['evidence_coverage']):>9s}")
    mc = d["mutation_controls"]
    lines += ["", f"Planted faults caught by the graders: {frac(mc['planted_faults_detected'])}. "
                  f"Valid alternatives flagged: {frac(mc['valid_alternatives_flagged'])}."]
    for f in mc["planted_faults"]:
        if not f["detected"]:
            lines.append(f"  NOT CAUGHT: {f['id']} ({f['fault']})")
    for a in mc["valid_alternatives"]:
        if a["flagged"]:
            lines.append(f"  WRONGLY FLAGGED: {a['id']} ({a['what']})")
    lines.append("")
    for f in d["findings"]:
        cases = ", ".join(sorted({c["case"] for c in f["failing_cases"]}))
        lines.append(f"{f['id']} {'reproduced' if f['reproduced'] else 'not reproduced'}: {f['title']} [{cases}]")
    return "\n".join(lines)


def main() -> int:
    d = sc.run_scorecard()
    OUT.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8", newline="\n")
    print(summary(d))
    print("\nwrote", OUT.relative_to(ROOT))
    mc = d["mutation_controls"]
    # The exit status is about the graders, not about the archived system: a planted fault that
    # is not caught, or a valid path that is flagged, means the scorecard itself cannot be read.
    return 0 if mc["planted_faults_detected"]["n"] == mc["planted_faults_detected"]["of"] \
        and mc["valid_alternatives_flagged"]["n"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
