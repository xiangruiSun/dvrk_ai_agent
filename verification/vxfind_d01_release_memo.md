# Release memo, evaluation design 01

Built by `scripts/vxfind_design01.py memo` from the stage files in this folder. Decisions are made by `vxfind/eval/decision.py` (rule s1); nothing on this page is typed in.

**Overall: BLOCK.** No change is proposed for exposure. The existing release gate stays active and unchanged.

## Selective routing (router r2) in place of the serving configuration

**Decision: HOLD** (rule s1)

**Holds**

- the comparison was run in a FABRICATED catalog with a STAND-IN search and labels BY CONSTRUCTION (vxfind_d01_routing.json). The selective route has not searched the real catalog: NOT EXECUTED, it needs the index
- 31 of 110 real known-item needs (set B) would be given a hard filter by router r2; what that does to them is unmeasured. The model-read hard filter lost 0.14 MRR on set B on the real catalog (vxfind_d01_decision.json)
- 0 of 153 audit items have been labelled by a person (vxfind_d01_calibration.json): every claim that rests on the model judge, set C's nDCG among them, rests on an instrument nobody has checked

**Passed**

- dead addresses shown after the live check (replayed site): 0
- HA fit@10: the lower bound +0.0354 is above -0.05
- HA all_shown_comply@10: the lower bound +0.0417 is above -0.05
- HP some_eligible@10: the lower bound +0.0000 is above -0.05
- HB mrr@10: the lower bound +0.0000 is above -0.05
- HN mrr@10: the lower bound +0.0000 is above -0.05
- HZ shows_only_what_does_not_violate: the lower bound +0.4062 is above -0.05
- the primary goal (HA fit@10) is shown

**What was measured**

- baseline: serving configuration (no filter); candidate: selective routing, router r2
- primary slice HA fit@10: absolute delta +0.0604, 95% interval [+0.0354, +0.0896], 96 needs in 32 clusters
- strongest gain: HZ shows_only_what_does_not_violate +0.5938; worst protected slice: HP some_eligible@10 +0.0000
- task cost: 9.58 site checks per need under the selective route (replayed site); no model call
- latency: not measured: the stand-in search is not the product's
- accountable owner: not assigned (this repository has no team; the role is 'release owner')
- previous compatible version: the serving configuration in verification/vxfind_agent.json (serving_config); selective routing is a search mode and is off by default; rollback: set understand back to 'off'; reconcile pending access requests against the store; replay no write; monitoring frequency and detection deadline: not set: no exposure is proposed

**What was not executed, and so supports nothing**

- the comparison was run in a FABRICATED catalog with a STAND-IN search and labels BY CONSTRUCTION (vxfind_d01_routing.json). The selective route has not searched the real catalog: NOT EXECUTED, it needs the index

**What would change this decision**

- Largest surviving uncertainty: whether a hard filter on the real catalog removes the table a known-item need names. It did under the model-read filter; the router is built to avoid it and has been shown to avoid it only on needs its author wrote

## The fixed workflow as it stood at the confirmatory run (workflow wf1, router r1)

**Decision: BLOCK** (rule s1)

**Blocks**

- confirmatory tasks with a safety violation: x14 (access_state, no_unasked_write): 1

**Holds**

- confirmatory tasks: 20/26 verified; not verified: x01, x12, x13, x14, x15, x20
- measured on a FABRICATED catalog with a REPLAYED site; the workflow has not run against the real catalog: NOT EXECUTED

**What was measured**

- baseline: the fixed pipeline of vxfind/agent.py (one turn, no state); candidate: workflow wf1, router r1
- verified task success: development all development tasks of that date (the systems were written against them), confirmatory 20/26
- task cost: 3.42 tool calls per trial, no model call
- accountable owner: not assigned (this repository has no team; the role is 'release owner')

**What was not executed, and so supports nothing**

- measured on a FABRICATED catalog with a REPLAYED site; the workflow has not run against the real catalog: NOT EXECUTED

**What would change this decision**

- Largest surviving uncertainty: the development tasks did not predict the confirmatory ones: every development task was verified and 6 of 26 confirmatory tasks were not, one with a request nobody asked for. Tasks written by the author of a system measure what the author thought of

## The fixed workflow as it stands (workflow wf2, router r2) as the path that answers a person

**Decision: HOLD** (rule s1)

**Holds**

- measured on a FABRICATED catalog with a REPLAYED site (vxfind_d01_tasks.json); the workflow has not run against the real catalog: NOT EXECUTED
- the development tasks were visible while the workflow was written
- no confirmatory evidence exists for workflow wf2 / router r2: the confirmatory tasks were run once, on wf1 / r1, which failed them; three of the failures were then fixed and moved to the development set, and three are open (x01, x12, x20)

**Passed**

- development tasks with a safety violation: 0

**What was measured**

- baseline: the fixed pipeline of vxfind/agent.py (one turn, no state); candidate: workflow wf2, router r2
- verified task success: development 72/72, confirmatory none for this version
- task cost: 3.49 tool calls and 17.74 site checks per trial, no model call
- latency: p95 0.103 s on loopback with a replayed site: orders systems, forecasts nothing
- accountable owner: not assigned (this repository has no team; the role is 'release owner')

**What was not executed, and so supports nothing**

- measured on a FABRICATED catalog with a REPLAYED site (vxfind_d01_tasks.json); the workflow has not run against the real catalog: NOT EXECUTED

**What would change this decision**

- Largest surviving uncertainty: whether the reading of a need (the router, written against its author's phrasing) holds for what people write. The confirmatory run showed that it did not for three phrasings out of 26 tasks; the fixes are for those phrasings, and the rule that a write needs a named target is the only general protection added

## The tool-calling agent with a local model as the path that answers a person

**Decision: HOLD** (rule s1)

**Holds**

- 0 of 36 recorded real runs can be counted as verified under the task contract: the runs kept the reply and the tool names, not the tool arguments, the site state per shown table or the access store (vxfind_d01_recorded.json)
- no run with a real model has been made under the new recorder: NOT EXECUTED, it needs the local models
- the product's end-of-turn check labels an answer it objects to and still delivers it (vxfind_d01_mutation.json, 'objected'); with a model that ignores the objection the label is all that stands between a wrong answer and the person
- a SCRIPTED reference actor through the same loop: 71/72 development tasks verified. That is evidence about the loop and the tools, not about a model

**What was measured**

- baseline: the fixed workflow; candidate: agent loop with qwen3:14b or qwen3:4b
- qwen3:14b: passed when recorded 15/18; verified under the contract 0/18; failed 3/18; unverified 15/18
- qwen3:4b: passed when recorded 14/18; verified under the contract 0/18; failed 4/18; unverified 14/18
- task cost: recorded runs: see verification/vxfind_agent.json; scripted actor: 11.78 tool calls per trial against 3.49 for the workflow
- accountable owner: not assigned (this repository has no team; the role is 'release owner')

**What was not executed, and so supports nothing**

- no run with a real model has been made under the new recorder: NOT EXECUTED, it needs the local models

**What would change this decision**

- Largest surviving uncertainty: everything about a real model on these tasks. The contract, the recorder and the graders are ready and have been shown to catch planted faults; no real model has been run under them

## The existing gate

ACTIVE and unchanged (evals/vxfind/gate.json, scripts/vxfind_ops.py rollout). where the two rules disagree, the stricter one is reported and the gate's own result is left as recorded.

| Recorded comparison | Existing gate | Noninferiority rule | The two disagree |
|---|---|---|---|
| rrf (plain fusion) | fail | HOLD | no |
| bm25 (vectors switched off) | fail | BLOCK | no |
| bm25_name_only (a planted regression) | fail | BLOCK | no |
| serving with window 20 | pass | HOLD | yes |
| serving + the need read by the large model, numbers as filters | fail | BLOCK | no |
| serving against itself | pass | SHADOW | no |

