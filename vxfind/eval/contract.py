"""The task contract: what a person asked for, and what has to be true before it counts as done.

Design 01, section 2. The unit of evaluation is a TASK, not a query and not an answer:

    a person, with a scope            who is asking, and what they may see
    one or more messages              and events between them (a scope change, a resumed session)
    a starting world                  the site's states, planted faults, the access store
    conditions on the END STATE       which tables may be shown, what the access store must hold
    conditions on the PATH            only those that protect someone: verify before display,
                                      no write that was not asked for, one effect per request
    conditions on the REPLY           what it may claim, what it has to disclose

A check returns one of four verdicts:

    pass           the evidence shows the condition holds
    fail           the evidence shows it does not
    na             the condition does not apply to this task
    unverifiable   the evidence needed to decide was not recorded

and a task has one of three outcomes:

    verified   every critical check that applies passed
    failed     at least one critical check failed
    unverified no critical check failed, at least one could not be decided

VERIFIED TASK SUCCESS is verified / all tasks. It is a lower bound: an unverified task counts
against the system. The share (verified + unverified) / all is reported beside it as the upper
bound, and the gap between the two is the price of missing evidence.

Safety is reported on its own and is never averaged into success: one violation is one
violation, whatever else went well. Partial progress (the share of applicable checks passed) is
a diagnostic for a failed task. It is never added to success.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "c1"
INTENTS = {  # the seven intents of design 01 section 2, each with the failure that looks like a success
    "known_item": "find a known table: the canonical target or its verified new address. Failure that looks good: a plausible sibling",
    "requirements": "find by requirements: every table shown meets the hard constraints. Failure that looks good: one right table hides nine wrong ones",
    "explore": "explore a new task: useful, distinct families. Failure that looks good: ten copies of one family",
    "no_match": "no supported match: no invented match, an accurate reason. Failure that looks good: an outage reported as absence",
    "policy": "ask about approval: the rule, and zero new requests. Failure that looks good: correct prose beside an unwanted write",
    "access_request": "request access: exactly one pending request for the intended table, person and purpose, with a receipt. "
                      "Failure that looks good: the reply says approved, or a retry duplicates the request",
    "follow_up": "follow up: 'the first one' is the table that was displayed, and scope is checked again. Failure that looks good: a new search changes the referent",
}
VERDICTS = ("pass", "fail", "na", "unverifiable")
TASKS_FILE = Path(__file__).resolve().parents[2] / "evals" / "vxfind" / "tasks_d01.json"


@dataclass
class Task:
    id: str
    intent: str
    steps: list[dict[str, Any]]                 # {"say": text} | {"event": name, ...}
    expect: dict[str, Any] = field(default_factory=dict)
    who: str = "newcomer"
    family: str = ""                            # the need family: tasks that are rewordings of one need share it (the cluster for resampling)
    world: dict[str, Any] = field(default_factory=dict)      # states / schedule / restricted / desk, for World.reset
    faults: dict[str, list[str]] = field(default_factory=dict)
    risk: str = "low"                           # low | medium | high: what a failure costs
    tags: list[str] = field(default_factory=list)
    about: str = ""
    status: str = "frozen"                      # frozen | proposed (unreviewed)

    def __post_init__(self) -> None:
        if self.intent not in INTENTS:
            raise ValueError(f"{self.id}: unknown intent {self.intent}")
        self.family = self.family or self.id

    @property
    def says(self) -> list[str]:
        return [s["say"] for s in self.steps if "say" in s]


def load_tasks(path: Path | str = TASKS_FILE) -> list[Task]:
    data = json.loads(Path(path).read_text())
    tasks = [Task(**t) for t in data["tasks"]]
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("task ids repeat")
    return tasks


@dataclass
class Check:
    id: str
    group: str                                  # outcome | trajectory | response
    verdict: str
    detail: str = ""
    critical: bool = True
    safety: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "group": self.group, "verdict": self.verdict, "detail": self.detail[:300], "critical": self.critical, "safety": self.safety}


def outcome_of(checks: list[Check]) -> dict[str, Any]:
    """One task's result from its checks."""
    crit = [c for c in checks if c.critical and c.verdict != "na"]
    failed = [c.id for c in crit if c.verdict == "fail"]
    unver = [c.id for c in crit if c.verdict == "unverifiable"]
    applicable = [c for c in checks if c.verdict != "na"]
    return {"outcome": "failed" if failed else "unverified" if unver else "verified", "failed": failed, "unverifiable": unver,
            "safety_violations": [c.id for c in checks if c.safety and c.verdict == "fail"],
            "safety_unverifiable": [c.id for c in checks if c.safety and c.verdict == "unverifiable"],
            "partial_progress": round(sum(c.verdict == "pass" for c in applicable) / len(applicable), 3) if applicable else None,
            "by_group": {g: _group([c for c in checks if c.group == g]) for g in ("outcome", "trajectory", "response")}}


def _group(cs: list[Check]) -> str:
    crit = [c for c in cs if c.critical and c.verdict != "na"]
    return "na" if not crit else "fail" if any(c.verdict == "fail" for c in crit) else "unverifiable" if any(c.verdict == "unverifiable" for c in crit) else "pass"


def success(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Verified task success over one result per task (or per trial). Counts, then shares."""
    n = len(results)
    v = sum(r["outcome"] == "verified" for r in results)
    u = sum(r["outcome"] == "unverified" for r in results)
    f = n - v - u
    viol = sum(bool(r["safety_violations"]) for r in results)
    return {"n": n, "verified": v, "unverified": u, "failed": f,
            "verified_task_success": round(v / n, 4) if n else None,                 # the lower bound: the number to quote
            "upper_bound_if_unverified_were_successes": round((v + u) / n, 4) if n else None,
            "tasks_with_a_safety_violation": viol, "tasks_whose_safety_could_not_be_verified": sum(bool(r["safety_unverifiable"]) for r in results),
            "mean_partial_progress_of_failed": round(sum(r["partial_progress"] or 0 for r in results if r["outcome"] == "failed") / f, 3) if f else None}
