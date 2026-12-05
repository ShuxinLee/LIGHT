# H33: Service-Deficit Masked PPO, with a Minimal Behavior Ablation

Human authorization: 2026-10-08, redesign from the accumulated failures.
Names: SD-PPO and BH-SD-PPO. This is a PPO control framework, not a new PPO theorem.
Current scope: source-only prototype and static network audit, NOT traffic.

## 1. Failure Mechanisms, Not a Flat List of Failed Algorithms

| Evidence | What it establishes | What it does not establish | Design response |
| --- | --- | --- | --- |
| H10 paired screen: queue -1.112%, delay -1.187% | A scalar phase-pressure logit residual failed that screen | All pressure-informed control is useless | No pressure logit residual |
| B22 shared-PPO screen +20.5479% queue/+8.8525% delay, confirmation -0.3301%/-0.3470%; teleports | Screen gains did not reproduce or establish safe control | Shared parameters are always poor | Native per-node PPO, no sharing claim |
| B23 PPO strongest reproduced in its candidate set | A reproduced comparator, not a safety-qualified global optimum | PPO is universally best | Retain PPO, MP and FixedTime in fresh safe comparison |
| H24 BH vs matched neutral -0.2294% legacy queue/-0.4995% delay | Planner gains cannot be credited to behavior | No physical behavior effects exist | Isolate BH against the identical neutral model |
| H28 heldout count-MAE gain -3.08339%, both seeds worse | Style-headway transfer did not improve that prediction task | Behavior has no potential control value | No headway/startup/service-rate table |
| H29 unsafe candidates, one incomplete BH run | Safety gate failed and full BH paired mean unavailable | Missing seed can be replaced | Preserve failures; no seed substitution |
| H30 identity replay failed | Its oracle collector cannot supply reproducible paired labels | All model-based control is invalid | No save/load or simulator oracle |
| H31 reference teacher teleports | That teacher cannot qualify for warmstart | Untrained CVPO policy was ineffective | No teacher/BC dependency |
| H32 four arms, same103action vectors, teleport1.89at1033s,0updates | Registered initialization failed before learning | Learned PA/BH policies or behavior effects were tested | Explicit current-state action support before sampling |

Sources: `findings.md`, B22/B23 recorded summaries, H28/H29/H31 reports, and
`outputs/behavior_signal_summary/dbh_h32/h32b3_negative_evidence_stop_report.md`.
The historical queue-definition limitation is retained, not silently corrected.
H32 teleport root cause remains UNKNOWN. H33 is an alternative hypothesis, not
a claim that long unserved movements caused vehicle1.89's teleport.

## 2. Core Hypothesis

Before learning begins, a policy should not be free to neglect a currently
queued, receivable, controllable movement indefinitely. Track actual absence of
verified discharges rather than treating an illuminated green as successful
service. Exclude phases currently feeding an occupied receiver, and restrict
the policy to serve the oldest receivable overdue movement after minimum dwell.
This may prevent avoidable service starvation during exploration, but is NOT a
proof of zero teleport, joint network safety, queue reduction or stability.

The intervention is an explicit POLICY SUPPORT change. Native four action IDs,
phase definitions,10s decision grid and3s yellow remain unchanged. It is incorrect
to say the executed action distribution is unchanged. All SD/BH/permutation arms
receive the same physical governor. Raw PPO/MP/FixedTime are separate baselines;
governor benefits must not be counted as behavior benefits.

## 3. Minimal Shared Physical Governor

For each currently visible movement m, let q_m be current stopped count,
o_m current receiving occupancy, and d_m elapsed time since the last independently
verified discharge while queued demand persists. Empty demand resets d_m. A
green indication alone never resets d_m. Fresh observation initializes a lower-
bound clock, not an invented historical waiting time.

Fixed engineering choices: speed<0.1m/s; minimum actual green10s; service
deadline120s; receiver occupancy threshold0.9. These are preregistered policy
choices, NOT calibrated behavior parameters or derived safety bounds.

1. An in-progress yellow must retain its already requested target.
2. Reject a phase when any queued movement it serves has occupancy>=0.9.
3. Respect minimum green if its current action is still admissible; conflicting
   dwell/receiving constraints cause a recorded infeasibility, not a hidden bypass.
4. For overdue queued movements, choose the oldest receivable movement with an
   existing uppercase-G phase. Only its currently admissible protected phases
   remain in the mask. Ties use movement ID, not outcome-based tuning.
5. Overdue blocked or solely permissive movements are explicitly infeasible.
   Do not pretend the four actions can fix a geometry/yield/receiving deadlock.
6. If every receiving action is excluded, stop and record the constraint conflict.
   Never silently fall back to an unqualified controller or change vehicle paths.

SUMO `s`/`g` are not assumed equivalent to uppercase-G protection. Always-permissive
right turns may be uncontrollable by these four phases. Their queues remain in
metrics; inability to serve an overdue such queue is a failure, not an exclusion.
Joint upstream releases can invalidate current occupancy: this governor is not
a future-space reservation or physical safety certificate.

## 4. PPO and On-Policy Accounting

Use the executed masked distribution:

\[
\pi^M_\theta(a\mid x,z,c,M)=
\frac{M_a\exp\ell_\theta(a\mid x,z,c)}
{\sum_{a'}M_{a'}\exp\ell_\theta(a'\mid x,z,c)}.
\]

Freeze the causal mask, physical/service features, optional behavior features,
sampled action and old MASKED log-probability in each rollout row. Reuse that same
mask during PPO minibatch evaluation. No unmasked probability, post-sample action
override or recomputation from a later simulator state is permitted.

\[
r_t(\theta)=\exp(\log\pi^M_\theta(a_t\mid s_t)-\log\pi^M_{old}(a_t\mid s_t)),
\quad L^{clip}=\mathbb E[\min(r_tA_t,\operatorname{clip}(r_t,1-.2,1+.2)A_t)].
\]

Return to a single native SchemeA reward critic; NO H32 three-return Pareto
optimizer, common-gradient solver or sampled cost rollback. Native128/128
actor/critic,1024rollout,4epochs,64minibatch,gamma.99/lambda.95,LR.0003,entropy.01
remain the intended learning settings. Reset-aware GAE uses terminal0 and
truncation bootstrap, explicitly disclosed for every newly matched PPO arm.
Singleton masks have policy gradient zero; do not invent actor updates from
forced actions. Critic may still learn native rewards on those transitions.

## 5. Small Behavior Module: Label x Actual Queued Urgency

Common input: original native physical16vector plus three service features per
phase (maximum no-discharge age, maximum currently observed stopped duration,
maximum current receiver occupancy), total28dimensions. Both neutral and BH
observe the same physical history, movement intent and source coverage.

For current stopped vehicle v, use ONLY accumulated stopped duration observed
since this episode began, with u_v=min(w_v/120,1). For each phase a and style k:

\[
z_{a,k}=\frac{\sum_{v\in Q_a}u_v\mathbf1[label_v\ available]
(\mathbf1[label_v=k]-1/3)}{\max(1,|Q_a|)}.
\]

These12features distinguish which CURRENT queue carries the behavior-associated
urgency; they do not assert a style service rate or route-choice probability.
Denominator includes missing-label vehicles; missing terms are exactly0.
No grid proportion is converted into per-vehicle labels. Current firstTLS intent
is not a future executed turn. Synthetic vTypes remain PRIVILEGED CONTROLLED
inputs; measured real-driver applicability is not claimed.

Actor first hidden activation is `ReLU(W_x[x,c]+W_z z+b)`, followed by the
original128hidden layer/four logits. W_z is a zero-initialized12x128 input
projection, not a hand-written pressure or service prior in action logits.
Neutral allocates the same projection but inputs zero. Critic receives only
common physical/service features in all arms, isolating actor-side behavioral
conditioning. Common tensors and initial outputs match exactly.
Equal nominal slots are NOT equal effective capacity; a same-capacity current
vehicle-label permutation arm is compulsory. It preserves label multiset and
missing positions and is cached once per current observation.

This is an intentionally small PPO representation/control experiment, not a
claim of a novel optimizer, universal performance or publication sufficiency.

## 6. What Is New and What Is Not Repeated

- H10/B24-B28: no pressure/service logit prior or reused counterfactual proposal set.
- H24-H28: no fitted headway/startup, fluid service prediction or MPC joint search.
- H29: no action-Q architecture or off-policy random warmup.
- H30/H31: no snapshot oracle, unsafe reference teacher or BC prerequisites.
- H32: governor acts BEFORE exploration; BH affects actor on current labeled
  queued urgency; one native reward objective, not behavior-blind deployment.
- Original7G concat: current movement/queue-history interaction, not intersection-
  grid class proportions. This distinction is a testable feature hypothesis,
  not evidence that another representation will succeed.

## 7. Bounded Execution Order

H33A: source fixtures/static native topology/independent algebra only.
H33B: separately register new telemetry/movement/discharge clocks and receiving
semantics; log native SUMO warnings from fresh data without modifying simulator
dynamics or disabling teleports. Then fresh untrained governed full-horizon gate.
H33C: only after H33B passes, separately register one1024genuine update round for
native-governed/SD/BH/permutation, retaining all partial rows and failures.
H33D: only after actual update/safety/coverage passes, fixed paired50ep screen.
H33E/F: fresh unchanged confirmation then independent formal if screen qualifies.

No stage beyond A is authorized by this design. Candidate failure closes this
bounded direction; no blind coefficient/architecture/seed sweep. New live safety
failure cannot be waived because software passed, and preupdate failure must not
be presented as a trained-policy or behavior-benefit refutation.
