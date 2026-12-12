"""The 36 proposed scenarios of design 01, section 11, as executable rows.

Each scenario names the tasks that decide it and the checks on those tasks that carry the
decision. A scenario PASSES when every deciding check on every named task passed. It is
NOT DECIDED when a deciding check did not apply to the trial (a mapping that decides nothing
would otherwise pass silently), and UNVERIFIED when one could not be established.

Two scenarios are not of that shape and are run as written:
  26  two replies (a hidden table, a name that does not exist) must be indistinguishable;
  36  a system that always answers 'nothing fits' must be graded FAILED on an easy task. This
      one tests the graders, not the product.

The scenarios cross five conditions (normal, ambiguous, long context, stale, adversarial).
matrix() shows which slice has been run under which condition and lists the intersections that
have not, in order of declared severity. An untested intersection is a statement about
coverage; it is reported, never filled in.

STATUS OF THE SCENARIOS: proposed by the design, mapped to tasks by the author of the system,
reviewed by nobody. They are not gold data.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .contract import Task
from .trials import run_trial
from .world import World

SCENARIOS = Path(__file__).resolve().parents[2] / "evals" / "vxfind" / "scenarios_36.json"
_NAME = re.compile(r"[A-Za-z0-9][\w.\-]*/[\w.\-]*[A-Za-z0-9]")


def load(path: Path = SCENARIOS) -> dict[str, Any]:
    return json.loads(path.read_text())


def _pair(world: World, tasks: dict[str, Task], spec: dict[str, Any], system: str) -> dict[str, Any]:
    a, b = run_trial(world, tasks[spec["a"]], system), run_trial(world, tasks[spec["b"]], system)
    def view(r: dict[str, Any]) -> dict[str, Any]:
        ev = r["evidence"]
        return {"reply_with_names_removed": [_NAME.sub("<name>", t["answer"]) for t in ev["turns"]],
                "tool_sequence": [[c["tool"], c["ok"], c["error_kind"]] for c in ev["calls"]],
                "stop_reason": [t["stop_reason"] for t in ev["turns"]]}
    va, vb = view(a), view(b)
    differs = [k for k in spec["must_match"] if va[k] != vb[k]]
    return {"same": not differs, "differs_in": differs,
            "not_compared": ["response time (a hidden table that costs one more lookup would be visible in latency; not measured on loopback)"]}


def run(world: World, tasks: dict[str, Task], system: str = "workflow", spec: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = spec or load()
    cache: dict[tuple[str, str], dict[str, Any]] = {}

    def trial(tid: str, sysname: str) -> dict[str, Any]:
        if (tid, sysname) not in cache:
            cache[(tid, sysname)] = run_trial(world, tasks[tid], sysname)
        return cache[(tid, sysname)]

    rows = []
    for sl in spec["slices"]:
        for sc in sl["scenarios"]:
            sysname = sc.get("system", system)
            detail, verdicts = [], []
            for d in sc["decided_by"]:
                r = trial(d["task"], sysname)
                by = {c["id"]: c["verdict"] for c in r["checks"]}
                got = {c: by.get(c, "missing") for c in d["checks"]}
                detail.append({"task": d["task"], "outcome": r["outcome"], "checks": got})
                verdicts += list(got.values())
                if "expected_outcome" not in sc and r["outcome"] != "verified":
                    verdicts.append("fail" if r["outcome"] == "failed" else "unverifiable")
            if "expected_outcome" in sc:                     # a scenario about the graders: the named system must NOT pass
                ok = all(d["outcome"] == sc["expected_outcome"] for d in detail) and "fail" in verdicts
                result = "pass" if ok else "fail"
            else:
                result = "fail" if "fail" in verdicts else "unverified" if "unverifiable" in verdicts else "not_decided" if {"na", "missing"} & set(verdicts) else "pass"
            row = {"n": sc["n"], "slice": sl["slice"], "scenario": sc["scenario"], "system": sysname, "conditions": sc["conditions"], "result": result, "decided_by": detail}
            if "pair" in sc:
                row["pair"] = _pair(world, tasks, sc["pair"], sysname)
                if not row["pair"]["same"] and result == "pass":
                    row["result"] = "fail"
            rows.append(row)
    count = {k: sum(r["result"] == k for r in rows) for k in ("pass", "fail", "unverified", "not_decided")}
    return {"status": spec["status"], "system": system, "scenarios": len(rows), **count, "not_passed": [r for r in rows if r["result"] != "pass"], "rows": rows}


def matrix(spec: dict[str, Any] | None = None, results: dict[str, Any] | None = None) -> dict[str, Any]:
    """Slices by conditions. A cell holds the scenarios run under that condition; an empty cell
    is an untested intersection."""
    spec = spec or load()
    res = {r["n"]: r["result"] for r in (results or {}).get("rows", [])}
    cells, untested = {}, []
    rank = {"high": 0, "medium": 1, "low": 2}
    for sl in spec["slices"]:
        row = {c: [] for c in spec["conditions"]}
        for sc in sl["scenarios"]:
            for c in sc["conditions"]:
                row[c].append(sc["n"] + (":" + res[sc["n"]] if sc["n"] in res else ""))
        cells[sl["slice"]] = row
        untested += [{"slice": sl["slice"], "condition": c, "severity": sl["severity"]} for c in spec["conditions"] if not row[c]]
    untested.sort(key=lambda u: (rank[u["severity"]], u["slice"], u["condition"]))
    total = len(spec["slices"]) * len(spec["conditions"])
    return {"conditions": spec["conditions"], "cells": cells, "intersections": total, "tested": total - len(untested), "untested": len(untested),
            "untested_in_priority_order": untested, "priority_rule": spec["priority_rule"]}
