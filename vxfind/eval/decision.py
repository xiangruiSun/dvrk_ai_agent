"""The statistical contract and the release decision (design 01, section 8).

The existing gate (`gate.py`) stays active and unchanged. It asks two things of a candidate:
is the drop on a protected query set larger than a set amount, and is a loss beyond chance. It
passes a change whose loss could not be told from zero. "Could not be told from zero" is weak
evidence that a change is safe: with 29 needs almost nothing can be told from zero.

This module adds the question the gate does not ask:

    NONINFERIORITY   the largest loss we tolerate on a protected slice is a margin m. A
                     candidate is shown to be no worse than that only when the LOWER bound of
                     the interval of (candidate - serving) is above -m.

        lower > -m                   noninferior     the data rule out the loss we refuse
        upper < -m                   inferior        the data show the loss we refuse
        otherwise                    inconclusive    more needs or more labels; not a pass

and fixes how the numbers are made:

    paired, on matched needs         candidate minus serving on the same need
    clusters, not rows               need families are resampled whole, so rewordings of one
                                     need and repeated trials of one task move together
    one primary goal                 named before the run; the protected slices are named with
                                     their margins before the run
    several confirmatory claims      Holm's step-down adjustment

and turns the evidence into one of four decisions with the reasons written out:

    BLOCK    a confirmed unauthorised exposure, an invalid access effect, a dead address shown,
             or a demonstrated regression beyond the margin
    HOLD     missing receipts or evidence, a grader control that failed, too few human labels,
             sparse no-answer evidence, or an interval that crosses the tolerated loss
    SHADOW   critical checks pass, the primary goal and the protected slices clear their
             margins, latency and cost fit the budget
    PROMOTE SELECTIVELY   shadow and limited exposure agree with the offline evidence, and the
             way back to the serving version was tested
"""
from __future__ import annotations

import random
from typing import Any, Sequence

DECISION_VERSION = "s1"
DECISIONS = ("BLOCK", "HOLD", "SHADOW", "PROMOTE SELECTIVELY")


# ---------------------------------------------------------------------------- resampling by cluster

def cluster_bootstrap(values: dict[str, float], cluster_of: dict[str, str], n: int = 5000, alpha: float = 0.05, seed: int = 17) -> dict[str, Any]:
    """Mean of `values` (unit -> number) with an interval from resampling CLUSTERS with
    replacement. The statistic is the mean over units, so a large cluster weighs what it holds."""
    groups: dict[str, list[float]] = {}
    for unit, v in values.items():
        groups.setdefault(cluster_of.get(unit, unit), []).append(v)
    names = sorted(groups)
    if not names:
        return {"mean": None, "ci95": [None, None], "units": 0, "clusters": 0}
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        tot = cnt = 0.0
        for _ in names:
            g = groups[names[rng.randrange(len(names))]]
            tot += sum(g)
            cnt += len(g)
        means.append(tot / cnt)
    means.sort()
    return {"mean": round(sum(values.values()) / len(values), 4), "ci95": [round(means[int(alpha / 2 * n)], 4), round(means[min(n - 1, int((1 - alpha / 2) * n))], 4)],
            "units": len(values), "clusters": len(names)}


def paired_cluster_bootstrap(base: dict[str, float], cand: dict[str, float], cluster_of: dict[str, str], n: int = 5000, seed: int = 19) -> dict[str, Any]:
    """candidate - baseline on the units both have, clusters resampled whole."""
    ids = sorted(set(base) & set(cand))
    diffs = {i: cand[i] - base[i] for i in ids}
    out = cluster_bootstrap(diffs, cluster_of, n=n, seed=seed)
    wins, losses = sum(d > 1e-12 for d in diffs.values()), sum(d < -1e-12 for d in diffs.values())
    naive = cluster_bootstrap(diffs, {i: i for i in ids}, n=n, seed=seed)
    return {"difference": out["mean"], "ci95": out["ci95"], "units": len(ids), "clusters": out["clusters"], "win_tie_loss": [wins, len(ids) - wins - losses, losses],
            "largest_losses": sorted(((round(d, 4), i) for i, d in diffs.items() if d < 0))[:5],
            "ci95_if_units_were_independent": naive["ci95"],
            "baseline_mean": round(sum(base[i] for i in ids) / len(ids), 4) if ids else None, "candidate_mean": round(sum(cand[i] for i in ids) / len(ids), 4) if ids else None}


# ---------------------------------------------------------------------------- the three verdicts on one slice

def noninferiority(difference: float | None, ci: Sequence[float | None], margin: float) -> dict[str, Any]:
    lo, hi = ci
    if difference is None or lo is None or hi is None:
        return {"verdict": "inconclusive", "why": "no interval", "margin": margin}
    if lo > -margin:
        v, why = "noninferior", f"the lower bound {lo:+.4f} is above -{margin:g}"
    elif hi < -margin:
        v, why = "inferior", f"the upper bound {hi:+.4f} is below -{margin:g}: the loss we refuse is shown"
    else:
        v, why = "inconclusive", f"the interval [{lo:+.4f}, {hi:+.4f}] crosses -{margin:g}: the loss we refuse is neither shown nor ruled out"
    return {"verdict": v, "why": why, "margin": margin, "difference": difference, "ci95": [lo, hi],
            "superior": lo > 0, "worse_beyond_chance": hi < 0}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm's step-down adjustment for a family of confirmatory claims."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, out, running, open_ = len(order), {}, 0.0, True
    for i, k in enumerate(order):
        adj = min(1.0, max(running, (m - i) * pvalues[k]))
        running = adj
        open_ = open_ and pvalues[k] <= alpha / (m - i)
        out[k] = {"p": pvalues[k], "p_adjusted": round(adj, 4), "rejected": open_}
    return out


# ---------------------------------------------------------------------------- the decision

def decide(*, safety: dict[str, int], slices: dict[str, dict[str, Any]], primary: str | None, holds: list[str], budget_ok: bool | None = None,
           shadow_agrees: bool | None = None, rollback_tested: bool | None = None, primary_p_adjusted: float | None = None, alpha: float = 0.05) -> dict[str, Any]:
    """One decision from the evidence.

    safety    counts of confirmed critical events (unauthorised exposure, invalid access effect,
              dead address shown). Any count above zero blocks.
    slices    name -> a `noninferiority` result (candidate - serving). `primary` names the slice
              that carries the improvement goal; every other slice is protected.
    holds     reasons the evidence is not enough, found elsewhere (missing labels, a grader
              control that failed, evidence that was not recorded)."""
    reasons: dict[str, list[str]] = {"block": [], "hold": list(holds), "passed": []}
    for name, n in safety.items():
        (reasons["block"] if n else reasons["passed"]).append(f"{name}: {n}")
    for name, s in slices.items():
        if s["verdict"] == "inferior" or (s.get("worse_beyond_chance") and s.get("difference") is not None and s["difference"] < -s["margin"]):
            reasons["block"].append(f"{name}: a regression beyond the margin is shown ({s['why']})")
        elif s["verdict"] == "inconclusive":
            reasons["hold"].append(f"{name}: {s['why']}")
        else:
            reasons["passed"].append(f"{name}: {s['why']}")
    if primary is not None:
        p = slices.get(primary)
        if p is None:
            reasons["hold"].append(f"the primary goal ({primary}) was not measured")
        elif not p.get("superior"):
            reasons["hold"].append(f"the primary goal ({primary}) is not shown: the interval of the gain includes zero")
        elif primary_p_adjusted is not None and primary_p_adjusted > alpha:
            reasons["hold"].append(f"the primary goal ({primary}) does not survive the adjustment for several claims (adjusted p = {primary_p_adjusted})")
        else:
            reasons["passed"].append(f"the primary goal ({primary}) is shown")
    if budget_ok is False:
        reasons["hold"].append("latency or cost is over the budget")
    if reasons["block"]:
        d = "BLOCK"
    elif reasons["hold"]:
        d = "HOLD"
    elif shadow_agrees and rollback_tested:
        d = "PROMOTE SELECTIVELY"
    else:
        d = "SHADOW"
        if shadow_agrees is None:
            reasons["passed"].append("no shadow or limited-exposure evidence exists yet, so this is as far as offline evidence can go")
    return {"decision": d, "reasons": reasons, "rule": DECISION_VERSION}


def reanalyse_gate(recorded: dict[str, Any], margins: dict[str, float]) -> dict[str, Any]:
    """Apply the noninferiority rule to comparisons that were ALREADY RUN on the real catalog
    (verification/vxfind_rollout.json): their differences and intervals are on record, so no
    new measurement is made here. Only the decision rule is new."""
    out: dict[str, Any] = {}
    for cand, d in recorded["decisions"].items():
        slices, ps = {}, {}
        for c in d["checks"]:
            cohort = c["check"].split(" ")[0]
            if c.get("difference") is None or cohort not in margins:
                continue
            slices[c["check"]] = noninferiority(c["difference"], c["ci95"], margins[cohort])
            slices[c["check"]]["needs"] = c.get("queries")
            ps[c["check"]] = c["p"]
        adj = holm(ps) if ps else {}
        gains = [k for k, s in slices.items() if s["superior"] and adj[k]["rejected"]]
        new = decide(safety={k: int(v) for k, v in recorded.get("floors_measured", {}).items()}, slices=slices, primary=None, holds=[])
        out[cand] = {"existing_gate": "pass" if d["passed"] else "fail", "noninferiority": {k: {x: s[x] for x in ("verdict", "difference", "ci95", "margin", "needs", "why")} for k, s in slices.items()},
                     "holm": adj, "gains_that_survive_holm": gains, "decision_on_protected_slices": new["decision"], "reasons": new["reasons"],
                     "the_two_rules_disagree": (d["passed"] and new["decision"] != "SHADOW") or (not d["passed"] and new["decision"] == "SHADOW")}
    return out


def memo(title: str, decision: dict[str, Any], facts: list[str], not_executed: list[str], next_steps: list[str]) -> str:
    """The release memo: one page a reviewer can check line by line."""
    r = decision["reasons"]
    lines = [f"# Release memo: {title}", "", f"**Decision: {decision['decision']}** (rule {decision['rule']})", ""]
    for head, key in (("Blocks", "block"), ("Holds", "hold"), ("Passed", "passed")):
        if r[key]:
            lines += [f"**{head}**", ""] + [f"- {x}" for x in r[key]] + [""]
    lines += ["**What was measured**", ""] + [f"- {x}" for x in facts] + [""]
    lines += ["**What was not executed, and so supports nothing**", ""] + [f"- {x}" for x in not_executed] + [""]
    lines += ["**What would change this decision**", ""] + [f"- {x}" for x in next_steps] + [""]
    return "\n".join(lines)
