"""The routing experiment: four policies, the same snapshot, the same requests (design 01, section 6).

    serving     the configuration in service: the need is searched as written, nothing filters
    universal   every number and attribute that can be read becomes a hard filter. The known
                stress comparator. The recorded run on the real catalog did this with a large
                model (A fit@10 +0.283, B MRR@10 -0.141). Here a RULE stands in for the model:
                it filters on everything `router.interpret` extracts, whatever its strength,
                and reads a number in a name as a count. DECLARED STAND-IN.
    selective   the router: only explicit, mandatory bounds filter; identifiers are searched as
                written; preferences boost
    oracle      the route a correct reading would take, from gold labels. Its gap to
                `selective` is what better intent recognition could still buy under these
                branches, and no more.

WHERE THE NEEDS COME FROM. The hermetic needs are generated from templates over the replay
world, so the strength of every constraint is known BY CONSTRUCTION ("at least N" is mandatory
because the template says so) and eligibility is computed exhaustively from the catalog's
records. No person labelled anything, and nothing here is called a human label.

WHAT THIS CAN AND CANNOT SHOW. The catalog is fabricated and the search backend is a stand-in,
so the SIZE of any difference says nothing about the real catalog. What carries over is the
logic: which needs a policy filters, what a wrong filter removes, where a target is lost.
The recorded run on the real catalog remains the only evidence about magnitude.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from ..agent import card
from ..catalog.parse import parse_row
from ..search.engine import Hit, SearchConfig
from ..search.router import ROUTER_VERSION, Constraint, Interpretation, clauses, interpret, plan
from .decision import noninferiority, paired_cluster_bootstrap
from .graders import holds
from .world import TASKS, World, card as make_card, checker

ROUTING_VERSION = "x1"
POLICIES = ("serving", "universal", "selective", "oracle")
ROBOT_WORDS = {"so_arm": "SO-101", "franka": "Franka Panda", "koch": "Koch arm", "aloha": "ALOHA", "piper": "AgileX Piper", "ur": "UR5e", "trossen": "WidowX",
               "lekiwi": "LeKiwi", "xarm": "xArm 7"}
QUERIES = Path(__file__).resolve().parents[2] / "evals" / "vxfind" / "queries"


# ---------------------------------------------------------------------------- needs with labels by construction

def hermetic_needs(world: World, seed: int = 20261213) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    text_of = dict(TASKS)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in world.records.values():
        slug = next((s for s in text_of if s in r["name"]), None)
        if slug and r.get("robot_family") and not r["owner"].startswith("vault"):
            groups.setdefault((r["robot_family"], slug), []).append(r)
    out: list[dict[str, Any]] = []

    def add(cohort: str, cluster: str, need: str, **gold: Any) -> None:
        out.append({"qid": f"{cohort}{len(out):03d}", "cohort": cohort, "cluster": cluster, "need": need, "gold": gold})

    usable = sorted(k for k, v in groups.items() if len(v) >= 4 and k[0] in ROBOT_WORDS)
    for fam, slug in usable:
        recs, robot, task = groups[(fam, slug)], ROBOT_WORDS[fam], text_of[slug].split(" on ")[0].split(" with ")[0]
        eps = sorted(r["total_episodes"] for r in recs if r["total_episodes"])
        if len(eps) < 3:
            continue
        n = eps[len(eps) // 2]                                   # about half the group meets it
        base = {"robot_family": fam, "slug": slug}
        c = f"{fam}:{slug}"
        m = [{"field": "min_episodes", "value": n, "strength": "mandatory"}]
        add("HA", c, f"{robot} {task}, at least {n} episodes", intent="attributes", constraints=m, **base)
        add("HA", c, f"I need {task} data from a {robot}. It must have no fewer than {n} episodes.", intent="attributes", constraints=m, **base)
        big = [{"field": "min_episodes", "value": max(eps) + 1000, "strength": "mandatory"}]
        add("HZ", c, f"{robot} {task}, at least {max(eps) + 1000} episodes", intent="attributes", constraints=big, **base)
        add("HP", c, f"{robot} {task}, around {n} episodes", intent="explore", constraints=[{"field": "min_episodes", "value": n, "strength": "ambiguous"}], **base)
        fps = rng.choice([r["fps"] for r in recs if r["fps"]] or [30])
        add("HP", c, f"{robot} {task}, ideally recorded at {fps:g} fps", intent="explore", constraints=[{"field": "fps", "value": float(fps), "strength": "preferred"}], **base)
        add("HA", c, f"{robot} {task}, it must be recorded at exactly {fps:g} fps", intent="attributes",
            constraints=[{"field": "fps", "value": float(fps), "strength": "mandatory"}], **base)
        add("HC", c, f"{robot} {task} with at least {n + 500} episodes and at most {n} episodes", intent="clarify",
            constraints=[{"field": "min_episodes", "value": n + 500, "strength": "ambiguous"}, {"field": "max_episodes", "value": n, "strength": "ambiguous"}], **base)
    # known items: the name as written; names that carry numbers; a name with an owner
    named = sorted(r["table_id"] for r in world.records.values() if not r["owner"].startswith("vault") and r["is_head"])
    for tid in rng.sample(named, 40):
        name = tid.split("/", 1)[1]
        add("HB", "id:" + tid, tid, intent="known_item", target=tid, constraints=[])
        add("HB", "id:" + tid, f"show me {name}", intent="known_item", target=tid, constraints=[])
    numbered = sorted(t for t in named if re.search(r"\d{2,}$|_\d+$", t))
    for tid in rng.sample(numbered, min(30, len(numbered))):
        name = tid.split("/", 1)[1]
        add("HN", "id:" + tid, f"the table {name} from {tid.split('/')[0]}", intent="known_item", target=tid, constraints=[])
    return out


def state_for(need: dict[str, Any], rec: dict[str, Any], strict: bool = True) -> str:
    """'eligible' | 'violates' | 'off_topic' | 'unknown' for one record under a need's gold labels."""
    g = need["gold"]
    if g.get("slug") and g["slug"] not in rec["name"]:
        return "off_topic"
    cons = [{"field": "robot_family", "value": g["robot_family"]}] if g.get("robot_family") else []
    cons += [c for c in g.get("constraints", []) if c["strength"] == "mandatory" or not strict and False]
    states = [holds(c, rec) for c in cons]
    if rec.get("total_episodes") == 0:
        return "violates"
    return "violates" if "violated" in states else "unknown" if "unknown" in states else "eligible"


# ---------------------------------------------------------------------------- the four routes

def universal_plan(i: Interpretation) -> dict[str, Any]:
    """STAND-IN for a reading that turns everything into a filter."""
    filters = []
    for c in i.constraints:
        if c.field == "in_identifier":
            if str(c.value).isdigit() and int(c.value) >= 10:
                filters.append({"range": {"total_episodes": {"gte": int(c.value)}}})
            continue
        cl = clauses(c)
        if cl is not None:
            filters.append(cl)
    boosts = [{"match": {"robot_type.text": {"query": i.robot_words, "operator": "or"}}}] if i.robot_words else []
    return {"text": i.need, "filters": filters, "boosts": boosts, "route": "filtered" if filters else "plain", "notes": ["universal: every readable number filters"]}


def oracle_plan(need: dict[str, Any]) -> dict[str, Any]:
    g = need["gold"]
    if g["intent"] == "known_item":
        return {"text": need["need"], "filters": [], "boosts": [], "route": "identifier", "notes": ["oracle: identifier"]}
    i = interpret(need["need"])
    filters, boosts = [], ([{"match": {"robot_type.text": {"query": i.robot_words, "operator": "or"}}}] if i.robot_words else [])
    for c in g.get("constraints", []):
        cl = clauses(Constraint(c["field"], c["value"], c["strength"], "", ""))
        if cl is not None:
            (filters if c["strength"] == "mandatory" and g["intent"] != "clarify" else boosts).append(cl)
    return {"text": need["need"], "filters": filters, "boosts": boosts, "route": "filtered" if filters else "plain", "notes": ["oracle: gold labels"]}


def route_for(policy: str, need: dict[str, Any]) -> dict[str, Any] | None:
    if policy == "serving":
        return None
    if policy == "universal":
        return universal_plan(interpret(need["need"]))
    if policy == "selective":
        return plan(interpret(need["need"]))
    return oracle_plan(need)


def run_policies(world: World, needs: list[dict[str, Any]], k: int = 10) -> dict[str, dict[str, Any]]:
    """policy -> qid -> {ids, pool, route, filters}. One engine, one snapshot, one budget."""
    eng, base = world.engine(), SearchConfig(name="serving")
    hidden = {"hidden_owners": world.hidden_for("newcomer")}
    out: dict[str, dict[str, Any]] = {p: {} for p in POLICIES}
    for need in needs:
        for p in POLICIES:
            route = route_for(p, need)
            res = eng.search(need["need"], base.but(k=k) if route is None else base.but(k=k, understand="selective"), visible=hidden, **({"route": route} if route else {}))
            out[p][need["qid"]] = {"ids": res.ids(), "pool": res.pool, "route": "plain" if route is None else route["route"], "filters": len(route["filters"]) if route else 0}
    return out


# ---------------------------------------------------------------------------- measures

def measure(world: World, needs: list[dict[str, Any]], runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per policy and cohort: the per-need values, their means, and the stage each loss happened at."""
    recs = world.records
    per: dict[str, dict[str, dict[str, float]]] = {p: {} for p in POLICIES}      # policy -> metric -> qid -> value
    stage: dict[str, dict[str, dict[str, int]]] = {p: {} for p in POLICIES}

    def put(p: str, metric: str, qid: str, v: float) -> None:
        per[p].setdefault(metric, {})[qid] = v

    def count(p: str, cohort: str, key: str) -> None:
        stage[p].setdefault(cohort, {}).setdefault(key, 0)
        stage[p][cohort][key] += 1

    for need in needs:
        co, qid, g = need["cohort"], need["qid"], need["gold"]
        eligible_all = {t for t, r in recs.items() if not r["owner"].startswith("vault") and state_for(need, r) == "eligible"} if co in ("HA", "HZ", "HP", "HC") else set()
        for p in POLICIES:
            run = runs[p][qid]
            ids, pool = run["ids"], set(run["pool"]) | set(run["ids"])
            if co in ("HB", "HN"):
                t = g["target"]
                put(p, f"{co} mrr@10", qid, next((1 / i for i, x in enumerate(ids, 1) if x == t), 0.0))
                count(p, co, "needs")
                count(p, co, "target_in_top10" if t in ids else "target_in_pool_only" if t in pool else "target_filtered_out" if run["filters"] else "target_never_retrieved")
                continue
            states = [state_for(need, recs[x]) for x in ids]
            viol = sum(s == "violates" for s in states)
            put(p, f"{co} violating_shown@10", qid, float(viol))
            count(p, co, "needs")
            if co == "HZ":                                         # nothing can meet it: the right list is empty
                put(p, "HZ shows_only_what_does_not_violate", qid, float(viol == 0))
                count(p, co, "empty_list" if not ids else "shows_a_violating_table" if viol else "shows_only_unverified_or_off_topic")
                continue
            if co == "HC":
                continue
            put(p, f"{co} fit@10", qid, sum(s == "eligible" for s in states) / 10)
            put(p, f"{co} some_eligible@10", qid, float("eligible" in states))
            if eligible_all:
                put(p, f"{co} all_shown_comply@10", qid, float(bool(ids) and viol == 0))       # an empty list earns nothing when a match exists
                heads_hide = [t for t in eligible_all if not recs[t]["is_head"] and t not in ids and
                              any(recs[x]["family"] == recs[t]["family"] and state_for(need, recs[x]) != "eligible" for x in ids)]
                put(p, f"{co} eligible_member_behind_an_ineligible_head", qid, float(bool(heads_hide)))
                count(p, co, "an_eligible_exists")
                count(p, co, "eligible_in_top10" if "eligible" in states else "eligible_in_pool_only" if eligible_all & pool else
                      "eligible_filtered_out" if run["filters"] else "eligible_never_retrieved")
    means = {p: {m: round(sum(v.values()) / len(v), 4) for m, v in sorted(per[p].items())} for p in POLICIES}
    return {"per_need": per, "means": means, "stages": stage}


def compare(needs: list[dict[str, Any]], per: dict[str, Any], base: str = "serving", margin: float = 0.05) -> dict[str, Any]:
    """Every policy against serving, paired by need, clusters resampled whole."""
    cluster = {n["qid"]: n["cluster"] for n in needs}
    out: dict[str, Any] = {}
    for p in POLICIES:
        if p == base:
            continue
        out[p] = {}
        for metric in ("HA fit@10", "HA all_shown_comply@10", "HP some_eligible@10", "HB mrr@10", "HN mrr@10", "HZ shows_only_what_does_not_violate"):
            if metric not in per[p] or metric not in per[base]:
                continue
            d = paired_cluster_bootstrap(per[base][metric], per[p][metric], cluster)
            d["noninferiority"] = {k: v for k, v in noninferiority(d["difference"], d["ci95"], margin).items() if k in ("verdict", "why", "superior", "worse_beyond_chance", "margin")}
            out[p][metric] = d
    return out


# ---------------------------------------------------------------------------- stage 1: the reading itself

def interpretation_on_gold(needs: list[dict[str, Any]]) -> dict[str, Any]:
    """The router against labels by construction: which hard filters it sets that it should not
    (a false hard filter can remove the only relevant table), which requirements it drops."""
    tp = fp = fn = tn = wrong_value = 0
    intent_ok = clar_tp = clar_fp = clar_fn = 0
    examples: dict[str, list[str]] = {"false_hard_filter": [], "dropped_requirement": [], "wrong_value": [], "missed_clarification": [], "needless_clarification": []}
    by_cohort: dict[str, dict[str, int]] = {}
    for n in needs:
        i, g = interpret(n["need"]), n["gold"]
        got = {c.field: c for c in i.constraints if c.strength == "mandatory" and c.field != "in_identifier"}
        gold = {c["field"]: c for c in g.get("constraints", []) if c["strength"] == "mandatory"}
        soft = {c["field"] for c in g.get("constraints", []) if c["strength"] != "mandatory"}
        b = by_cohort.setdefault(n["cohort"], {"needs": 0, "false_hard_filter": 0, "dropped_requirement": 0, "hard_filter_route": 0})
        b["needs"] += 1
        b["hard_filter_route"] += int(plan(i)["route"] == "filtered")
        for f in set(got) | set(gold) | soft:
            if f in got and f in gold:
                tp += 1
                if got[f].value != gold[f]["value"] and float(got[f].value) != float(gold[f]["value"]):
                    wrong_value += 1
                    examples["wrong_value"].append(f"{n['need']!r}: {f} read as {got[f].value}, is {gold[f]['value']}")
            elif f in got:
                fp += 1
                b["false_hard_filter"] += 1
                examples["false_hard_filter"].append(f"{n['need']!r}: {f}={got[f].value}")
            elif f in gold:
                fn += 1
                b["dropped_requirement"] += 1
                examples["dropped_requirement"].append(f"{n['need']!r}: {f}={gold[f]['value']}")
            else:
                tn += 1
        want_intent = "known_item" if g["intent"] == "known_item" else "other"
        intent_ok += int(("known_item" if i.intent == "known_item" else "other") == want_intent)
        if g["intent"] == "clarify":
            clar_tp += int(bool(i.clarification))
            clar_fn += int(not i.clarification)
            if not i.clarification:
                examples["missed_clarification"].append(n["need"])
        elif i.clarification:
            clar_fp += 1
            examples["needless_clarification"].append(n["need"])
    return {"router": ROUTER_VERSION, "needs": len(needs), "labels": "BY CONSTRUCTION (the template fixes each constraint's strength); not human labels",
            "hard_filters": {"correct": tp, "false_hard_filter": fp, "dropped_requirement": fn, "correctly_not_filtered": tn, "wrong_value": wrong_value},
            "known_item_vs_other_correct": f"{intent_ok}/{len(needs)}",
            "clarification": {"asked_when_needed": clar_tp, "missed": clar_fn, "asked_needlessly": clar_fp},
            "by_cohort": by_cohort, "examples": {k: v[:5] for k, v in examples.items()}}


def interpretation_on_committed_queries() -> dict[str, Any]:
    """The router on the 230 REAL needs committed in evals/vxfind/queries. Deterministic, no index,
    no model. For A the generator's own specification is the reference for each field. For B, C
    and D there is no reference for constraint strength: only the route counts are facts."""
    out: dict[str, Any] = {"router": ROUTER_VERSION, "what": "REAL committed needs; the reading only. What a route does to the ranking needs the index, which is not here."}
    for kind in "ABCD":
        rows = [json.loads(ln) for ln in (QUERIES / f"{kind}.jsonl").read_text().splitlines() if ln.strip()]
        routes: dict[str, int] = {}
        fields: dict[str, dict[str, int]] = {}
        fam_ok = 0
        examples: list[str] = []
        for q in rows:
            i = interpret(q["need"])
            r = plan(i)["route"]
            routes[r] = routes.get(r, 0) + 1
            if kind == "A":
                spec = q["spec"]
                fam_ok += int(i.robot_family == spec.get("family"))
                got = {c.field: c.value for c in i.constraints if c.strength == "mandatory" and c.field != "in_identifier"}
                for f in set(got) | set(spec["constraints"]):
                    d = fields.setdefault(f, {"in_spec": 0, "read_as_mandatory_and_equal": 0, "missed": 0, "wrong_value": 0, "extra": 0})
                    if f in spec["constraints"]:
                        d["in_spec"] += 1
                        gv, sv = got.get(f), spec["constraints"][f]
                        if gv is None:
                            d["missed"] += 1
                            examples.append(f"missed {f}: {q['need']!r}")
                        elif gv == sv or (isinstance(gv, list) and sv in gv) or (isinstance(gv, (int, float)) and isinstance(sv, (int, float)) and float(gv) == float(sv)):
                            d["read_as_mandatory_and_equal"] += 1
                        else:
                            d["wrong_value"] += 1
                            examples.append(f"{f} read as {gv}, spec {sv}: {q['need']!r}")
                    else:
                        d["extra"] += 1
                        examples.append(f"extra {f}={got[f]}: {q['need']!r}")
            elif r == "filtered" and len(examples) < 6:
                examples.append(f"{[(c.field, c.value) for c in i.by_strength('mandatory')]}: {q['need'][:140]!r}")
        out[kind] = {"needs": len(rows), "routes": dict(sorted(routes.items()))}
        if kind == "A":
            out[kind].update(robot_family_equal_to_spec=f"{fam_ok}/{len(rows)}", fields=fields)
        out[kind]["examples"] = examples[:6]
    return out


# ---------------------------------------------------------------------------- stage 4: does the deciding evidence reach the model?

def context_experiment() -> dict[str, Any]:
    """The card a model reads is cut to fit a budget. Move one deciding sentence through the
    beginning, middle and end of a description, keep everything else fixed, and see at which
    cut it is still there. Also: which record fields a card carries at all."""
    filler = ("The recording room has grey walls and two softboxes. Operators rotated every hour. The table was cleaned between sessions and the "
              "arm was recalibrated each morning. ") * 3
    decisive = "Every episode was recorded with a wrist camera."
    out: dict[str, Any] = {"cuts": [330, 240, 170, 120, 80, 50, 25], "positions": {}}
    for pos, text in (("beginning", decisive + " " + filler + filler), ("middle", filler + decisive + " " + filler), ("end", filler + filler + decisive)):
        rec = parse_row("x/y", "x", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z", 0, 0, ["LeRobot"],
                        make_card("piper", 200, 30, ("wrist", "top"), description=text))
        survive = {}
        for cut in out["cuts"]:
            c = card(Hit("x/y", 1, 1.0, rec), 1, cut)
            survive[str(cut)] = "wrist camera" in c.get("summary", "")
        out["positions"][pos] = {"in_the_stored_summary": "wrist camera" in (rec.get("summary") or ""), "summary_chars": len(rec.get("summary") or ""), "in_the_card_at_cut": survive}
    rec = parse_row("x/y", "x", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z", 0, 0, ["LeRobot"], make_card("piper", 200, 30, ("wrist", "top"), description="Short."))
    c = card(Hit("x/y", 1, 1.0, rec), 1)
    out["fields_a_search_card_carries"] = sorted(c)
    out["required_fields_not_on_the_card"] = [f for f, k in (("camera names", "cameras"), ("format version", "codebase_version"), ("number of cameras", "n_cameras")) if k not in c]
    out["not_executed"] = "whether a model's selection stays the same when the sentence moves: needs a model"
    return out


# ---------------------------------------------------------------------------- stage 5: delivery

def delivery(world: World, needs: list[dict[str, Any]], runs: dict[str, Any], policy: str = "selective") -> dict[str, Any]:
    """What the live check changes: addresses that would have been shown dead, and what checking costs."""
    check = checker(world)
    world.reset()
    shown = dead = moved = changed = 0
    needs_with_dead = 0
    for n in needs:
        ids = runs[policy][n["qid"]]["ids"]
        if not ids:
            continue
        v = check(ids)
        shown += len(ids)
        d = sum(x["state"] == "gone" for x in v)
        dead += d
        moved += sum(x["state"] == "moved" for x in v)
        changed += sum(bool(x.get("changed_since_indexed")) for x in v)
        needs_with_dead += int(d > 0)
    return {"policy": policy, "needs": len(needs), "tables_in_top10": shown, "dead_before_the_live_check": dead, "moved": moved, "changed_since_indexed": changed,
            "needs_whose_top10_held_a_dead_address": needs_with_dead, "dead_after_the_live_check": 0,
            "site_checks": len(world.desk.site.log), "checks_per_need": round(len(world.desk.site.log) / max(1, len(needs)), 2),
            "note": "REPLAYED site. After the check a gone table is dropped by construction; the count before it is what serving the index alone would show."}
