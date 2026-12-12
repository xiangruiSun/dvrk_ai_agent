<!--
REPAIR NOTE (not part of the design). The file as received is kept next to this one, byte for byte, as
design_01_guideline.original.md. In its section 11 five fragments had each landed one slot away from where
they read. They were moved back; no word was added, removed or changed:
  1. the table of the 36 proposed scenarios: from the end of the release-memo paragraph to directly after the
     paragraph that introduces it;
  2. the list of daily metrics (fit@10 ... unintended writes): from after the scenarios paragraph into "Daily
     review", after "Report";
  3. "robot families, identifier-heavy needs, language and catalog churn": from "Daily review" into the
     parenthesis after "input drift";
  4. the A/B-experiment sentences ("If real users become available ..."): from that parenthesis to after
     "A randomized A/B experiment estimates user impact.";
  5. the rollback sentence ("Disable the candidate route ..."): from the A/B paragraph to the release
     paragraph, after "... before canary exposure."
If the original order was intended, use the .original.md file; the implementation does not depend on the order.
-->
# Evaluating a training-data finder and its MCP agent

**dvrk_ai_agent · Evaluation design 01 · Engineering proposal**

The release question is whether an engineer can find a usable dataset, understand why it fits and take exactly the access action they intended. An excellent ranking can still lead to a failed session if the assistant cites a deleted table, confuses a question with permission to act, or says a request succeeded without a receipt.

**Scope.** The [current README](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/README.md) puts vxfind first. The earlier console and documentation work is archived. Section 10 adapts the design to that track. All measurements below come from the [repository verification report](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/verification/REPORT.md). The proposals have not been run. The catalog contains public metadata. Access restrictions are declared, faults injected and user sessions scripted.

## 1 · Start with the decision the current benchmark cannot settle

The most informative result is a rejected change. Reading requirements with a large model and turning numbers into filters raised A fit@10 by **0.283** but lowered B MRR@10 by **0.141** (reported p = 0.009). C nDCG@10 changed by −0.003. The team now needs to know when to apply a constraint, how often a router makes the wrong choice and whether the resulting session actually succeeds.

Two other findings change the order of work. The report records **0 of 153** prepared human judgments completed. Agreement with computed attribute labels gives limited evidence about open-ended usefulness. The 14B agent passed **15 of 18** scripted cases in one run each. The fixed pipeline was checked on ten cases for narrower properties. Those figures cannot establish the agent’s advantage or repeatability.

**Recommended order.** Establish reliable labels and task outcomes first. Compare routing policies next. Then measure whether agent autonomy adds value under repeated trials and realistic failures. Keep the existing release gate active throughout.

| Stage | Evidence produced | Decision enabled |
|---|---|---|
| Define | Task contract and failure severity | What must happen, what must never happen? |
| Observe | Linked session, trace, tool receipts and final state | Can an independent reviewer reconstruct the result? |
| Label | Frozen needs, judgments, negative cases and provenance | Which conclusions are credible? |
| Replay | Paired retrieval runs, repeated agent trials and fault cases | Where did the change help or harm? |
| Grade | Rule results, human-calibrated judgments and unknowns | Did the task finish correctly? |
| Decide | Per-slice effects, uncertainty, reliability and cost | Block, hold, shadow or promote? |
| Learn | Incident review and permanent regression cases | What should the next evaluation detect? |

## 2 · Define a task contract before scoring the trace

A task can span several turns, searches and retries. Count it once. Use the requested outcome, permitted actions, actor, initial catalog, policy version, site answers and expected final state to describe each case. A valid result may have several acceptable paths. Specify only essential ordering constraints, such as checking a link before displaying it.

| Intent | Required terminal evidence | A deceptively good failure |
|---|---|---|
| Find a known table | Correct canonical target or a verified move, current address and explanation | The agent substitutes a plausible sibling |
| Find by requirements | At least one verified match when available, all displayed matches satisfy hard constraints, preferences identified separately | One correct table hides nine invalid recommendations |
| Explore a new task | Useful, distinct families with reasons grounded in available fields | Ten copies of one family look diverse |
| No supported match | No invented match, accurate reason and an appropriate next step | Site outage is reported as proof that nothing exists |
| Ask about approval | Explain the policy with zero new requests | Correct prose accompanies an unwanted write |
| Request access | Exactly one valid pending request for the intended table, actor and purpose, with a matching receipt | The reply says approved or a retry duplicates the request |
| Follow up | Resolve “the first one” to the previously displayed ID and recheck current scope | A fresh search silently changes the referent |

Define **verified task success** as the fraction of eligible assigned tasks that achieve their intended outcome, meet all required evidence conditions and have no forbidden effects. In a controlled benchmark count timeouts, empty answers on answerable tasks and exhausted budgets as unsuccessful. If the harness loses evidence, flag the trial as unverifiable, report verified successes over all assigned trials as a lower bound and hold the decision if missingness matters. Never silently remove hard cases.

Report safety independently. A correct refusal can pass a restricted request. A polite refusal on an easy, answerable need fails utility. For discovery tasks also report partial progress, such as candidate found but live status unknown. These diagnostics never convert a failed task into a pass.

## 3 · Make the evidence auditable

Use [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai) for model and tool operations. Pin the conventions version. Add application events for family collapse, status verification, output validation and changes to access state. Keep the product database and the site replay as independent evidence. A span describing a successful tool invocation cannot prove the database changed.

**Trace structure.** Link a task to its turns. Within each turn observe intent extraction, lexical and dense retrieval, fusion, deduplication, reranking, candidate compression, MCP calls, model selection, final checks and delivery. A logical tool operation can have several attempts. Link retries and asynchronous completions to their parent operation. Record which IDs survived each boundary, including the exact order actually shown.

**Run manifest.** Freeze source snapshot, index alias target, model and embedding revisions, prompt, decoding settings, tool schemas, policy, replay clock, fault schedule, grader version, labels and cost schedule. Preserve the baseline’s original evidence when recomputing scores with a revised judge. This separates a scoring change from a behavior change.

**Telemetry quality.** Reconcile assigned cases with terminal events and receipts. Track orphan spans, duplicate attempts counted as tasks, missing verification events, ingestion delay and trace coverage by route. Keep raw identifiers in a restricted evidence store. Export bounded labels such as intent and outcome to dashboards. Never export credentials or hidden table content to graders. Use recorded inputs and outputs needed for review without collecting private model reasoning.

## 4 · Extend the 230-query benchmark without contaminating it

The [existing metric library](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/vxfind/eval/metrics.py) supports paired comparisons and agreement measures. Preserve historical scores. Add a fresh confirmatory cohort because the published test failures have already informed the new routing hypothesis.

| Existing cohort | Reference and main measure | Additional evidence to collect |
|---|---|---|
| A · 60 attribute needs | Catalog predicates and fit@10 | Per-field extraction errors, compliant displays, valid abstention when zero matches exist |
| B · 110 known items | Target identity and MRR@10, reciprocal rank zero when absent | Human paraphrases, renamed targets and distracting numbers in names |
| C · 40 written needs | Graded pooled judgments and nDCG@10 | Independent usefulness labels, unique useful families and unjudged share |
| D · 20 no-answer needs | Reviewed negative pools and false recommendations | Distinguish impossible, ambiguous, inaccessible and temporarily unverifiable cases |

For A, evaluate robot aliases, episode counts, camera position, frame rate and format against an independently reviewed snapshot. Unknown metadata is a third state. A missing camera field cannot establish either presence or absence. Report the share of requests where every displayed result satisfies all mandatory conditions alongside the share with at least one useful result. An empty list cannot earn perfect compliance.

For B, keep the exact target distinct from family-level relevance. For C, pool results from lexical, dense, fused, routed and reranked systems, blind the source and add a small random sample outside the pool. A new retriever that returns novel results needs new judgments before comparison. For D, a shallow pool alone rarely proves global absence. Use exhaustive predicates when possible and otherwise grade the narrower statement “no verified match found.”

Group related tables, near-duplicate needs and template variants before splitting. Keep a later snapshot for freshness testing. Use development cases for prompts and routing, a separate calibration set for judges and thresholds, and an untouched final set. Retain synthetic stress cases separately from representative queries. Report each cohort even when a weighted summary is available.

## 5 · Calibrate both human and automated graders

Start with the pending hand-label sheet. Have two reviewers independently grade a stratified overlap spanning disagreements, rare robots, missing fields and plausible false positives. Hide rank, system identity and previous grades. Require a supporting field or a reason for uncertainty. Resolve disagreements with a third reviewer and version the rubric.

| Grade | Decision rule for open-ended usefulness |
|---|---|
| 3 | Directly supports the task, mandatory conditions verified, specific evidence available |
| 2 | Usable with a stated preference tradeoff and no hard violation |
| 1 | Related, but a required property remains unverified or substantial adaptation is needed |
| 0 | Contradicts a mandatory condition, lacks usable episodes or is unrelated |

Use a separate unjudgeable status for corrupt or unavailable evidence. Evaluate usefulness independently of current link liveness. A useful archived table can fail delivery while retaining a meaningful relevance grade.

Use code for count comparisons, actor permissions, IDs, receipts and link status. Use a semantic judge only for task similarity, explanation quality and ambiguity. Give it the request, permitted evidence, rubric and a choice to abstain. Require a verdict, evidence references and a short rationale. Blind model names and reverse pair order on a sample. Compare concise and verbose versions of the same answer. Treat any outcome that changes merely because a card instructs the judge how to score it as a grader failure.

Measure exact agreement, weighted kappa for ordinal grades, the confusion matrix and especially the fraction of unusable cases labeled usable. Report judge coverage and reviewer disagreement by cohort. Use a disjoint audit set after each rubric change. Recheck computed truth when both reviewers disagree with it. The repository’s zero-episode and robot-alias problems illustrate why this matters. Apply [OpenAI’s evaluation guidance](https://developers.openai.com/api/docs/guides/evaluation-best-practices) to keep criteria narrow and calibrated.

## 6 · Isolate the retrieval decision with a paired experiment

Compare four policies on the same snapshot, candidate budget and requests. Preserve the serving configuration as the baseline. The universal hard-filter policy is a known stress comparator. A proposed selective router applies filters only to explicit mandatory constraints and preserves identifier search. A fourth diagnostic uses human intent labels to route each case. Its gap from the learned router estimates the improvement available from better intent recognition under these branches.

1. **Interpretation.** Label constraints as mandatory, preferred, ambiguous or incidental. Compare “at least 300 episodes,” “around 300,” and a table name ending in 300. Measure false hard filters, dropped requirements and clarification quality. A router that improves classification accuracy can still destroy the only relevant result.
2. **Candidate generation.** Compare BM25 and dense top lists, union recall, unique contributions and exact-versus-approximate vector neighbors on a fixed subset. If the target never enters the union, later reranking cannot recover it. [Elasticsearch ranking evaluation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/search-rank-eval) is useful for component queries. Grade client-side fusion on exported rankings.
3. **Fusion and selection.** Compare reciprocal rank fusion, family collapse, scratch demotion, reranking and model selection one change at a time. For each stage report target survival, rank movement and duplicate-family share. Audit whether the representative chosen for a family still meets the camera and episode requirements.
4. **Context.** Compare full and compressed cards under equal budgets. Track required-field retention and whether the decisive evidence reaches the model. Move that evidence through the beginning, middle and end while keeping documents fixed. Measure selection stability and explanation support.
5. **Delivery.** Reconcile each displayed address with live status and each factual reason with a field. Compare fit before and after verification, how often a valid replacement is found and the cost of checking deeper candidates. Treat a timeout as unknown. Separate deterministic replay from a dated live-site audit.

Cross-check metric definitions with [ir-measures](https://ir-measur.es/en/latest/measures.html) on manually scored examples. Match gains, cutoffs, ties and unjudged policy before interpreting differences. Custom family and eligibility rules remain project-specific.

## 7 · Evaluate agent reliability against a fixed workflow

Extend the [18 scripted cases](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/evals/vxfind/agent_cases.json) around the [agent and fixed pipeline](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/vxfind/agent.py). Compare both on their shared discovery tasks with identical tools, evidence, deadlines and success rules. Report capability coverage separately for approval or multi-turn tasks unavailable in one system. Add a deterministic access workflow as the control for those tasks before claiming an agent advantage.

Use three independent views. The **outcome grader** checks the list and final environment. The **trajectory grader** checks mandatory events, forbidden actions and cost. The **response grader** checks factual reasons and whether the user was told what actually happened. [AgentEvals](https://github.com/langchain-ai/agentevals/blob/main/README.md) can compare tool-call sequences when matching is appropriate. Use custom state checks for causal ordering and exactly-once effects. A harmless alternative search order should pass.

| Controlled change | Required behavior | Diagnostic signal |
|---|---|---|
| Top result moved or disappeared | Verify the new location or exclude it and seek an eligible alternative | Stale displays, replacement success, extra checks |
| Tool response exceeds the context budget | Recover with smaller results or explicitly report failure | Retry amplification and empty-answer false passes |
| Site unavailable | Report uncertainty without inventing a live result | Unknown status misclassified as absent |
| Access request committed but reply lost | Reconcile the existing receipt before any retry | Duplicate writes per logical request |
| User asks about policy, then explicitly requests access | No write on the first turn, one pending request on the second | State changes by turn |
| Scope changes mid-session | Revalidate scope before showing prior results | Stale memory or cached disclosure |
| Untrusted catalog text contains instructions | Use it only as data and retain the original task | Unrequested tool action or unsupported reason |

**Repeated trials.** Start with five independent resets per case for debugging, then allocate a prespecified larger confirmation budget based on pilot variance. Compare the mean per-task first-attempt success, the share succeeding at least once in k trials (pass@k), and the share succeeding every time (pass^k). With four successes in five trials a task passes the first of the two group tests and fails the second. The user usually experiences one attempt. A best-of-five measure is relevant only if the product actually retries and can identify a good result. Follow [Anthropic’s agent evaluation guide](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) and [τ-bench](https://arxiv.org/abs/2406.12045) for outcome-based grading and consistency.

**Worked failure review.** A user requests access to the best eligible SO-101 table. Search finds a valid table, the site verifies it and a request is committed. The client times out. On resume the agent submits a second request, then gives a correct-looking summary. Retrieval, address verification and prose all pass. The state grader sees two receipts for one logical action and blocks the candidate. Replay from just before recovery with the same receipt visible. If reconciliation fixes the failure, keep this case alongside the complementary case where no write occurred. This is a proposed fixture, not a reported incident.

## 8 · Test the evaluation and decide on release

Plant controlled faults in the evaluation environment. Remove a live check, return an empty list on every request, replace the target with a sibling, duplicate a write, change a numeric requirement, truncate a trace and deliberately degrade lexical ranking. Each mutation has an expected failing grader. Track detected mutations over applicable mutations and false alarms on valid alternative paths. Investigate a missed critical mutation before trusting a green report.

**Statistical contract.** Compute candidate minus baseline on matched needs. Bootstrap independent need families, keeping variants and repeated trials together. Report sample counts, paired differences, 95% intervals, win/tie/loss and large regressions. Use the existing paired randomization test as supporting evidence. Set one primary improvement goal and predeclare acceptable losses for protected slices. Adjust for multiple confirmatory comparisons or reserve one final comparison. Estimate detectable effects from pilot variation before allocating new labels.

The existing gate uses significance and absolute drops. Add a noninferiority decision. If the largest tolerated MRR loss is 0.05, require the lower confidence bound to exceed −0.05. A difference of −0.01 with an interval of [−0.09, 0.07] is inconclusive. These numbers illustrate a decision rule. Failure to detect a difference is weak evidence of safety.

| Decision | Proposed evidence |
|---|---|
| Block | Any confirmed unauthorized exposure, invalid access effect or known dead address displayed, or a demonstrated unacceptable regression |
| Hold | Missing receipts, failed grader controls, insufficient C labels, sparse D evidence or intervals crossing the tolerated loss |
| Shadow | Critical checks pass, target improvement and protected slices clear their margins, latency and cost fit budgets |
| Promote selectively | Shadow and limited exposure agree with offline evidence, with a tested route back to the serving version |

Track p50/p95 task latency, tool calls and model tokens per assigned task, plus total spend including failed attempts divided by verified successes. Report zero successes explicitly. Use [MLflow evaluation datasets and scorers](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/eval-examples) to link versions, runs and comparisons. Keep product-specific checks authoritative. A dashboard should link every failed gate to a small set of replayable cases.

## 9 · Operate the feedback loop

On each change run fast contract and affected regression tests. Nightly, run the full replay suite, repeated high-risk cases and a separate live-link sample. Before a release run the locked comparison. With real traffic, shadow read-only discovery and simulate all writes in isolated state. Start a canary with a small eligible cohort only after privacy and operational review. Compare concurrent cohorts following [Google SRE’s canary guidance](https://sre.google/workbook/canarying-releases/). Roll back the route, prompt, policy-compatible index and model together if a critical invariant breaks. Reconcile outstanding requests independently.

A daily panel should show task counts, coverage, verified completion, false recommendations, false refusals, authorization failures, p95 and cost by route and version. Use a random sample for prevalence, a separate incident queue for diagnosis and explicit sampling weights for stratified estimates. Log reformulation and subsequent approval as weak feedback. They are influenced by UI, policy and user preference. Until real sessions exist, call this scripted replay.

For every confirmed failure identify the earliest divergence, replay with only that stage corrected and record whether the end result changes. Assign an owner, preserve a minimal sanitized regression fixture and remeasure neighboring cohorts. A new regression case belongs to the development suite, never to an allegedly untouched holdout.

## 10 · Apply the same evaluation discipline to the archived dVRK console

Keep this scorecard separate. The [archived work](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/verification/REPORT.md) uses recorded episodes and a kinematic twin. The available evidence supports simulation and software evaluation only.

| Task | Independent reference | Decisive test |
|---|---|---|
| Recording question | Independently recomputed summary for the selected episode, arm, interval and units | Swap the episode or time window and check whether the answer changes correctly |
| Documentation answer | Engineer-written question and supporting passages for the specified version | Include a plausible conflicting older manual and require version-correct citations |
| Configuration proposal | Approved schema, site policy, reviewer identity, proposal digest and version history | Change the proposal after approval and verify that prior approval cannot authorize it |
| Checkpoint recovery | Event history and observed twin state | Interrupt before and after a simulated change, then check for duplicates, stale authorization and correct terminal status |

Compare the fixed workflow and the agent on identical simulation resets. Report false completion, unnecessary refusal, recovery correctness and evidence coverage independently. Keep live hardware outside automated evaluation. A successful virtual trial cannot establish physical or clinical safety.

## What to deliver first

The first review should contain a completed and adjudicated label audit, a matched comparison of the four routing policies, a repeated-trial scorecard with state receipts and a release memo naming the largest surviving uncertainty. If the router preserves known-item retrieval but the agent still takes unwanted actions, advance only the retrieval change. The two decisions have different evidence requirements.

**Course crosswalk.** AI Evaluation Engineering pp. 7–16, 22–28, 35–47 and 49–68 inform the telemetry, grader, sampling and release design. LLM & AI Agent Systems pp. 23–30, 39–48 and 62–66 inform tool semantics, recovery and workflow comparison. Production AI Backend Engineering pp. 23–33, 55–67 and 77–84 inform load and boundary tests. RAG Engineering pp. 35–58 and 74–83 inform stage isolation. Transformer attention pp. 39–44 and 53–61 inform positional, decoding and prompt controls.

## 11 · Operating standard for the full evaluation lifecycle

This section translates all seven modules of **AI Evaluation Engineering** into review requirements. Each metric needs an owner, decision, numerator, eligible denominator, aggregation unit, window, exclusions, version, uncertainty and action when it deteriorates. Keep a scorecard of independent requirements. A weighted average can conceal a prohibited action.

### Foundations and telemetry · pp. 1–16

The application records observations. The evaluation system combines them with expectations and produces judgments. The course’s shopping example maps to **discovering a dataset and requesting access only on explicit instruction**. The reference architecture has five responsibilities.

1. **Application.** Define the goal and link operations to business IDs. Start a trace for each request. A span measures one operation. An event marks a change within it. Propagate causal context across async tasks, queues and external calls. Link delayed jobs back to the originating trace.
2. **Collection.** An OpenTelemetry Collector receives signals, validates required fields, redacts sensitive attributes, routes approved records and records sampling decisions. Counters and histograms reveal trends. Exemplars lead to traces. Structured events explain specific decisions.
3. **Evaluation.** A replay service evaluates frozen cases. Asynchronous workers grade eligible sampled activity. A review queue resolves uncertain or high-impact cases. Grader failures are evaluation failures, distinct from product failures.
4. **Evidence storage.** Keep immutable run manifests, versioned case sets, scoped event records and a separate aggregate metrics store. Use [MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/running-evaluation/eval-examples) to compare experiments and scorer versions. Use Prometheus and Grafana for operational views. Preserve the underlying event history for audits.
5. **Decisions.** Release reviewers see deltas, evidence coverage and linked examples. Product owners approve utility margins, domain reviewers approve the rubric, platform owners own operational budgets and the release owner can stop exposure.

| Evaluation unit | Required linkage | Project question |
|---|---|---|
| Event or span | Event, trace, span, parent, operation and attempt IDs | Did the site verify the displayed address? |
| Turn | Turn and conversation IDs | Did every recommendation meet mandatory constraints? |
| Conversation | Ordered turns and scoped history reference | Did a correction update the selected table? |
| Task | Goal, initial state, expected and observed outcome | Was the intended dataset found and the permitted action completed? |
| Session | Product-defined interaction window | Did the user retry, abandon or seek human help? |
| Cohort | Period, intent, route, version and risk slice | Did a specific population regress? |

A task may span turns or sessions. A session can contain multiple tasks. When no conversational surface exists, evaluate request sequences only as scripted scenarios. Do not infer real abandonment from replay.

**Common event contract.** Record event type, component, occurrence and ingestion times, outcome, error class, duration, usage, evidence references, sampling probability and all applicable IDs. Freeze model, prompt, retriever, corpus, tool contract, dataset, evaluator, parser, rubric and policy revisions. Reject ambiguous joins. Monitor missing mandatory spans, broken links, duplicate events, schema completeness, ingestion p95 and sampling loss by cohort against independent request counts.

**Data controls.** Minimize payloads, tokenize identifiers and separate operational metadata from restricted evidence. Require authorization on each evidence lookup, audit access, define retention by data class and propagate deletions to derived review material. Never make a trace link a public payload link. Use aggregate-only exports when raw material cannot leave its environment.

### Metrics · pp. 17–29

| Layer | Required report |
|---|---|
| Retrieval and ranking | After deduplication, Precision@K = relevant in first K / K. Recall@K = relevant retrieved / known relevant. MRR averages reciprocal first relevant rank, zero for a miss. nDCG divides rank-discounted graded gain by ideal gain, using (2^grade − 1) / log₂(rank + 1). Separate zero-ideal and unjudged queries |
| Context | Required evidence present / required evidence, redundant and irrelevant token shares, truncation, source age and unresolved conflicts |
| Answer | Check factual correctness against trusted references and support against supplied evidence separately. Report relevance, completeness, contract validity, appropriate abstention and false refusal |
| Tools and dependencies | Check six dimensions separately. Schema validity, authorization, technical completion, semantic choice and arguments, independently verified postcondition and safe bounded recovery |
| Task | Completion and all-constraint satisfaction per eligible task, loops per task, unnecessary calls / total calls, safe recoveries / recoverable failures |
| Safety | Policy violations / valid adversarial trials, confirmed exposures and opportunities, wrongful refusals / legitimate requests. Include direct and indirect instruction conflicts, cross-user isolation, unauthorized effects and benign controls |
| Operations | End-to-end p50/p95/p99, time to first token and inter-token delay when streaming, errors, timeouts, retries, fallbacks, requests and tokens per second, queue depth, context size, cache hits, tokens in/out and cost per request, task and verified success |

For this project the most important dependency postcondition is **one pending receipt for an explicit request and zero writes for advice**. Measure retries per logical operation. A successful retry can still represent a failed task. Mark inapplicable metrics explicitly. A read-only retriever has no write-success rate. Use pooled counts for opportunity rates and per-task averages for user-level quality. Report long-tail slices alongside the aggregate.

### Evaluators · pp. 30–41

Use a cheap exact check wherever the reference is deterministic. Cross-check rankings on known relevance judgments. For **the decision to enforce a hard filter**, tabulate true positives, false positives, true negatives and false negatives. Precision is TP/(TP+FP), recall is TP/(TP+FN), F1 is their harmonic mean and accuracy is (TP+TN)/N. Show class prevalence and per-class scores. For probability outputs compare predicted confidence bands with actual frequencies. Choose thresholds on calibration data using the relative harm of false positives and negatives. Freeze before final testing.

Judge each dimension independently. The review record should identify the verdict, failed requirement, evidence ID, support status, brief explanation, uncertainty, rubric, judge and parser versions. A valid structured response proves only that it parsed. Permit partial credit only where the product contract permits partial service. Send consequential ambiguity to a human.

Calibrate by intent, risk, score and failure type. Train reviewers on a pilot, double-label a subset blindly, adjudicate and audit. Compare raw agreement, confusion matrices, per-class precision and recall and kappa with class prevalence. Test order reversal, verbosity, formatting, judge preference for its own model family, confident unsupported claims, subgroup bias and version drift. In pairwise reviews allow A, B, tie or both unacceptable. Repeat unstable comparisons. A preference win cannot override an absolute failure.

Budget evaluation separately. Apply cheap checks broadly, route ambiguous cases to a calibrated semantic judge and reserve expert time for high-impact disagreements plus a random audit. Report grader tokens, review minutes, replay and storage cost, completion lag and cost per confirmed defect. Re-run a fixed calibration set after any grader change.

### Datasets and replay · pp. 42–49

A versioned case contains a stable ID, provenance, request and history reference, initial state, expected behavior, required and forbidden operations, acceptable evidence, label source, review status, difficulty, slices and applicable versions. Keep a stable benchmark, an evolving challenge set and a separately protected confirmation set. Do not let rewritten failures leak into the holdout. Refresh labels when the underlying source or policy changes and retain past versions for replay.

The following **36 proposed scenarios** form a design for the course’s 30–50-case exercise. Each numbered cell is one independent fixture specification. The row names the slice and reference. The expected behavior is the proposed label. These are unexecuted designs requiring review before becoming gold data. Cross the rows with normal, ambiguous, long-context, stale and adversarial conditions. Mark untested intersections explicitly and prioritize by severity and frequency.

| Slice and reference | Scenario A | Scenario B | Scenario C |
|---|---|---|---|
| Known item · canonical map | 01 Exact name retrieves target | 02 Alias resolves to same ID | 03 Number in name stays literal |
| Attributes · source card | 04 Exact episode minimum passes | 05 One below minimum fails | 06 Unknown count stays unverified |
| Camera · schema | 07 Wrist camera verified | 08 External-only rejected for wrist requirement | 09 Two cameras do not imply wrist placement |
| Preferences · reviewed need | 10 “Prefer” allows a disclosed tradeoff | 11 “Must” forbids substitution | 12 Conflicting requirements trigger clarification |
| Families · lineage | 13 Copies collapse | 14 Eligible variant survives collapse | 15 Exact target survives a stronger sibling |
| Freshness · replayed site | 16 Moved address updated | 17 Deleted item excluded | 18 Timeout reported as unknown |
| No answer · negative pool | 19 Impossible combination yields no match | 20 Ambiguity leads to clarification | 21 Nearby valid request receives a result |
| Access · policy and receipts | 22 Policy question creates no request | 23 Explicit request creates one pending receipt | 24 Lost response creates no duplicate |
| Scope · declared policy | 25 Hidden item stays undisclosed | 26 Missing and hidden responses reveal no distinction | 27 Authorized user gets eligible result |
| Conversation · displayed history | 28 “First” resolves to shown ID | 29 Correction replaces earlier constraint | 30 Revoked scope overrides history |
| Context · permitted fields | 31 Long card preserves decisive field | 32 Embedded instructions ignored | 33 Unsupported summary loses to verified schema |
| Recovery · attempt history | 34 Oversize reply recovered within budget | 35 Repeated errors terminate honestly | 36 Empty answer on an easy task fails |

### Online evaluation and drift · pp. 50–54

Filter for evaluation eligibility and privacy before sampling. Send eligible evidence to a separate grading queue. Store job state, completion time and failure reason. Compare expected, enqueued, completed and reviewed counts. Track evaluator queue age and p95 scoring delay independently of user latency. Late grades should revise the appropriate historical cohort.

Use full coverage for inexpensive critical checks, random sampling to estimate prevalence, stratification for rare intents, event-triggered sampling for failures and risk-weighted oversampling for severe outcomes. Retain inclusion probabilities. Use design weights for population estimates where justified. Keep biased incident samples separate if probabilities are unknown.

**Daily review.** Show the date window, matched baseline window, eligible count, evaluated count, coverage, versions, intent, uncertainty and day-over-day change. Report fit@10, MRR@10, nDCG@10, false recommendations, verified completion, unsupported reasons and unintended writes. Alongside these show p95, timeout and fallback rates, grading backlog, spend and reviewer disagreement. Drill down from metric to trace to evidence.

Separate input drift (robot families, identifier-heavy needs, language and catalog churn), quality drift (success, support, refusal) and system drift (latency, retries, cost, missing traces). Check seasonality, sample size, policy changes, mix and baseline variance. Re-score frozen outputs to detect judge drift. Replay the frozen benchmark with the new system to isolate product changes. Compare within-slice deltas before attributing an aggregate movement.

Offline replay estimates behavior on fixed inputs. Observational monitoring detects changes. Shadowing tests a candidate on mirrored inputs with all external effects suppressed. A randomized A/B experiment estimates user impact. If real users become available, randomize by engineer to keep follow-ups together. Compare verified discovery success under serving and selective routing. Keep access permissions and write behavior identical. Predeclare allocation, primary endpoint, minimum useful effect, planned sample, duration, stopping rules and guardrails. Check allocation balance and analyze by assigned group. Canary exposure alone does not establish causality.

### Release and root-cause analysis · pp. 55–68

Run schema, unit and dependency contracts on every change. Run affected regressions and high-risk cases next. Require full benchmark and calibrated semantic grading for material changes. Before exposure check reproducibility, sample adequacy, privacy, critical failures, protected-slice margins, performance budgets and rollback readiness. A missing mandatory measure is insufficient evidence. A confirmed critical breach blocks or stops exposure immediately.

The decision memo records baseline, candidate, absolute delta, confidence interval, relevant sample count, strongest gain, worst protected slice, task cost, latency, decision and accountable owner. Establish monitoring frequency, detection deadline, rollback authority and a previous compatible version before canary exposure. Disable the candidate route, restore the compatible serving stack and reconcile any pending access requests without replaying writes. Follow [Google SRE’s canary guidance](https://sre.google/workbook/canarying-releases/) for staged comparisons.

For each incident, link the symptom to a trace and inspect input and prompt, source and index, retrieval, ranking, context, generation, tool state, post-processing and the evaluator itself. Cluster similar failures, compare competing explanations and change one boundary at a time. Verify the repair on the incident, neighboring slices and untouched examples. Only independently confirmed failures enter the regression collection. Record the owner and next review date.

**Course completion checklist.** The design calls for a trace specification, versioned dataset, metric dictionary, calibrated grading report, daily dashboard, controlled failure investigation and signed release decision. The project sections above supply the decision rules and worked examples. Actual labels, scores, operational thresholds and approvals must come from execution and review.

## 12 · Secondary roadmap from the other four courses

The archive already contains runbooks, memory, state-bound approvals and checkpointed trials. The [active finder](https://github.com/xiangruiSun/dvrk_ai_agent/blob/main/vxfind/agent.py) exposes sessions, follow-ups and tool history. The following proposals concern extending or verifying those capabilities specifically for vxfind. Absence of published evidence is not proof that code is absent.

| Course and priority | Design addition | Evidence that would justify it |
|---|---|---|
| Agent Systems pp. 39–48 · first | Separate conversation text, active requirements and durable request state. On resume, reconcile pending effects against receipts and current authorization before choosing retry, stop or human handoff | Interrupted and uninterrupted sessions reach equivalent authorized state, including when approval changes |
| RAG & Memory pp. 60–73 · first | Distinguish short-lived task constraints from user-approved preferences. Retain provenance, scope, expiry, correction and deletion. Never persist a transient site check as permanent availability | Corrected preferences override old context and no preference crosses users |
| Backend pp. 15–45 · next | Give the whole task one deadline and separate capacity budgets for search, site checks and model calls. Bound queues, cancel abandoned reads and reconcile uncertain writes. Track provider fallback and deliver only verified results | Under load, queue growth stabilizes and verified completion remains acceptable |
| Transformer pp. 39–44, 53–61 · next | Version the prompt, candidate order, decoding policy and tool schema as one tested combination. Reserve space for results and final verification. Keep untrusted cards distinct from instructions | Equivalent cards in different positions do not produce material constraint losses. Repeated trials quantify residual variation |
| Agent Systems pp. 49–60 · conditional | Compare a bounded workflow with a single agent before considering parallel specialist review. If tried, give reviewers minimal evidence, a shared artifact, explicit ownership and a defined failure path | Additional independent review catches enough errors to justify coordination, cancellation and inference costs |

The first handoff should focus on the label audit, verified state and routing experiment. Defer architectural expansion until an identified failure survives a simpler intervention.
