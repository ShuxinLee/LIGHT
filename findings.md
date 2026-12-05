# Findings

## Latest Direction: H29 Architecture Redesign, Not Validated Control

- The human requested a genuinely different algorithm after H28. The fixed
  style-service transfer branch remains closed, not rescued by renamed gates.
- H29 replaces the fluid-service/PPO-prior mechanism with a small movement-masked
  phase-competition Q architecture and a planned PFRL DoubleDQN learner. Current
  pressure, observable moving demand and receiving-lane conditions inform phase
  values. No style-dependent headway/startup model is fitted.
- Each arm has2222 parameters. Neutral and behavioral arms use identical pooled
  kinematics; only a zero-initialized optional block of style-conditioned motion
  statistics differs. This is a testable proposal, not evidence of behavior gain.
- B22 deferred FRAP/MPLight because its example phase map did not match the repaired
  network. They were not ruled out by a valid control comparison. H1 flat PPO-ATS,
  H11 count deltas and B24 style-count actor residuals do not test this architecture,
  but their failures warn that richer input alone does not guarantee improvement.
- Nineteen synthetic-fixture tests PASS: four-action layout, sixteen-node Q shape,
  capacity/initial equality, gradient isolation, missing behavior, permutation,
  padding, malformed data and one optimizer update. Real mapping, live collector,
  common reward, PFRL wrapper, smoke and traffic performance remain unverified.
- Synthetic vType style access is privileged controlled input, not observed field
  calibration. Grid-time aggregate shares cannot invent per-vehicle style means.
- No simulation or old experiment was rerun. Formal1701-1705 remain unread.
  The same heartbeatdbh is ACTIVE on the new bounded integration task, temporarily
  every180min because shared short capacity is10%, below15%; resumes only after
  capacity permits. No purchase/reset-credit use, and no long-training authorization.
- See experiments/h29-movement-competitive-ddqn/design_v1.md. Do not describe the
  prototype as a completed controller, a 10% success or a proven optimum.

## Current understanding

1. The present PPO baseline is strong and nearly saturates throughput. A 10%
   throughput gain is physically implausible in the current fixed-demand run.
2. The largest defensible optimization headroom is in queue and approximate delay.
3. Raw behavior concatenation is numerically and semantically weak because behavior
   shares are small compared with lane counts and missingness is not represented.
4. The current gate is not reliably better than concatenation. More capacity alone
   is therefore not a sufficient hypothesis.
5. Transportation-informed traffic state should be tested before increasingly
   complex attention structures. FRAP, CoLight, and Advanced-XLight all motivate
   concise demand/pressure representations and structured coordination.

## Hypotheses

- **H1 Advanced traffic state:** incoming counts, incoming waiting counts, current
  phase, and normalized phase duration should improve observability over lane count
  alone while preserving the action and reward definitions.
- **H2 Reliability-aware FiLM:** behavior state should include an observed/fallback
  indicator and normalized sample count. Identity-initialized FiLM should condition
  traffic features without destabilizing the PPO baseline.
- **H3 Behavior-conditioned residual experts:** Calm/Neutral/Aggressive shares should
  mix small residual policy experts around a shared base policy. Uniform fallback
  should collapse to the shared base.
- **H4 Parameter sharing:** homogeneous intersections may benefit from shared policy
  parameters and pooled experience, but this is deferred until H1-H3 establish a
  stable observation and fusion design.

## Lessons and constraints

- Never select a candidate from one favorable seed.
- Do not compare reward magnitudes across algorithms with different reward generators.
- Preserve PPO, route files, action definitions, and all prior outputs as frozen evidence.
- A candidate that improves only throughput by less than 0.5% is not considered a
  solution to the present performance problem.

## Open questions

- Does explicit queue/phase information account for most of the attainable gain?
- After controlling for richer traffic state, does behavior context add measurable gain?
- Is a single context-conditioned policy trained under dynamic behavior variation
  necessary to demonstrate genuine adaptability?

## Implementation evidence

- The v2 smoke batch completed 4/4 on CUDA with the fixed-route, signal-only
  boundary intact.
- A genuinely observed balanced behavior record now carries `observed=1` and
  nonzero count-based reliability, while the uniform missing-data fallback carries
  `observed=0` and zero reliability. This removes a concrete ambiguity in v1.
- FiLM and residual experts are zero/identity initialized, so any screening gain
  must be learned from the frozen training protocol rather than supplied by a
  favorable hand-coded initial policy.

## Rejected hypothesis

- **H1 Advanced traffic state was rejected.** Across screening seeds 51/52/53,
  PPO-ATS produced queues 16.0064, 15.1981, and 15.8873 versus PPO-LC queues
  10.4849, 13.4590, and 9.8536. It also degraded travel time and throughput.
  Richer observations are therefore not automatically better in this independent
  PPO setup; representation scale, optimization burden, or missing coordination
  may dominate the additional traffic information.
- **H2 Reliability-aware FiLM on the advanced state was rejected.** Across the
  same frozen seeds, DBH-FiLM-PPO produced queues 18.5000, 16.8066, and 13.0040,
  losing all three paired queue comparisons against PPO-LC. Mean queue and travel
  time changes were -44.430% and -5.573% under the improvement convention, and
  throughput changed by -1.049%, so the frozen gate and guardrails both failed.
  Because H2 inherited the already-rejected H1 traffic representation, this result
  rejects the combined design rather than reliability-aware FiLM in isolation.
- **H3 Behavior-conditioned residual experts on the advanced state were
  rejected.** Queues were 16.6165, 17.1203, and 13.3236 on seeds 51/52/53,
  yielding 0/3 queue wins and -40.300% mean queue improvement relative to PPO-LC.
  Travel time and delay also exceeded the frozen guardrails. Like H2, this result
  is confounded by the failed H1 state, but it rules out advancing the combined
  advanced-state residual-expert design to 200-episode confirmation.
- **H5 Reliability-aware FiLM on the frozen PPO lane-count state was rejected
  after independent confirmation.** On seeds 81/82/83 it won only 1/3 paired
  queue comparisons and changed mean queue by -0.118% under the improvement
  convention. Travel time, delay, and throughput stayed within the frozen
  one-percent guardrails, but the preregistered 10% queue target and 2/3-win
  requirement both failed. The earlier 50-episode 2/3 win pattern did not
  replicate at 200 episodes, so the FiLM candidate is retained as a negative
  result rather than tuned around the confirmation seeds.

## Current direction after the initial screening

- The full frozen H1-H3 screening batch completed 12/12 with no failed runs or
  harmful runtime errors, and none of the three candidates passed the blind gate.
- H5 is now triggered exactly as preregistered: test reliability-aware FiLM on
  the original PPO lane-count state with unseen paired seeds 71/72/73. This is the
  next clean falsification of behavior fusion without the failed H1 expansion.
- H4 parameter sharing remains preregistered and orthogonal. It should be tested
  after H5 so parameter-sharing gains are not conflated with this behavior-fusion
  isolation test.

## H5 screening result

- H5 completed all six frozen runs on unseen seeds 71/72/73 with no runtime
  failures. DBH-LC-FiLM-PPO beat PPO-LC on queue in seeds 71 and 72, satisfying
  the preregistered 2/3 screening gate, and its mean travel-time, delay, and
  throughput changes remained within the one-percent guardrails.
- The effect is not yet a positive result: seed 73 degraded queue by 32.85%, and
  the three-seed mean queue improvement was -9.41%. The aspirational 10% target
  was not met. The screening gate only authorizes independent confirmation; it
  does not establish robust improvement.
- H5 therefore advances to the frozen 200-episode seeds 81/82/83. Confirmation
  success remains locked to at least 10% mean queue reduction, at least 2/3 queue
  wins, and the original one-percent travel, delay, and throughput guardrails.

## H2 interpretation guard

- H2 currently combines reliability-aware FiLM with the H1 advanced traffic
  state. Because H1 has failed, an H2 failure would not by itself prove that
  behavior conditioning is ineffective. It would motivate a predeclared follow-up
  that applies the same reliability context to the original PPO lane-count state,
  thereby separating behavior fusion from the failed traffic-state expansion.

## Direction after H5 confirmation

- H5 shows that identity-initialized behavior modulation can preserve PPO-level
  performance, but it does not provide a reproducible queue benefit under the
  frozen confirmation protocol.
- The next falsifiable hypothesis is the already-preregistered H4 parameter-sharing
  test. H4 keeps the exact PPO lane-count observation, clipped objective, reward,
  phase action, OD, and route paths, while sharing actor/critic parameters and
  pooling on-policy experience across homogeneous intersections.
- Pooled trajectories must retain per-intersection GAE boundaries; naively
  interleaving transitions would leak returns across intersections and is not an
  acceptable implementation of parameter sharing.

## H4 screening result

- H4 completed all six frozen 50-episode runs on paired seeds 91/92/93 with no
  runtime failures. Shared-PPO-LC beat PPO-LC on queue in all 3/3 seeds.
- The blind analyzer reports mean improvements of 12.968% queue, 1.902% travel
  time, 9.849% delay, and 0.253% throughput. The preregistered screening gate and
  all one-percent degradation guardrails pass; the aspirational 10% queue target
  is also met at screening length.
- This is promising screening evidence, not a confirmed result. H4 therefore
  advances exactly as preregistered to independent 200-episode seeds 101/102/103,
  where the same 10% mean queue target, 2/3 queue-win rule, and guardrails remain
  frozen. No screening seed is reused for confirmation.

## H4 independent confirmation result

- H4 completed all six frozen 200-episode runs on independent seeds 101/102/103
  without failed runs or harmful runtime errors. Shared-PPO-LC reduced queue in
  all 3/3 paired seeds, so the direction of the structural effect reproduced.
- The mean paired improvements were 1.336% queue, 0.183% travel time, 0.194%
  delay, and 0.083% throughput. All one-percent degradation guardrails passed.
- The preregistered 10% mean queue target did not pass. H4 is therefore rejected
  under the frozen confirmation success rule, despite retaining a modest and
  reproducible 3/3 queue benefit. The 12.968% screening gain contracted after
  200 episodes because the independently trained PPO baseline caught up.
- This result rules out presenting parameter sharing alone as the requested large
  improvement. It does support shared parameters as a stronger structural
  backbone for the next behavior-aware test.

## Direction after H4 confirmation

- The next falsifiable hypothesis is H6, behavior-conditioned parameter sharing.
  It compares Shared-DBH-FiLM-PPO against Shared-PPO-LC, not against the weaker
  independent-agent baseline, so any gain must come from behavior conditioning
  beyond parameter sharing.
- H6 is an interaction test motivated by two prior results: H4 supplied a modest
  reproducible structural gain, while H5 showed that reliability-aware FiLM did
  not help independently trained agents. H6 asks whether pooled shared learning
  makes behavior context usable as intersection-specific conditioning.
- H6 may not launch until a behavior-data entry audit confirms nonzero observed
  coverage and measurable spatial or temporal variation. A default-only or
  constant context would make the hypothesis untestable and will stop the batch.

## H6 entry audit and smoke

- The real-observed behavior context passes the preregistered testability audit,
  but only with strong caveats. During the 3600-second window, 24/64
  intersection-time queries have an observed row and only 15/64 (23.438%) have
  nonzero reliability. Nine of sixteen intersections receive any effective
  context.
- The context is not constant: five observed context values occur, nine
  intersections change context over time, and all four queried time bins contain
  spatial variation. H6 can therefore test behavior conditioning rather than a
  default-only input.
- Evidence quality is sparse. Effective records contain at most two trips and
  reliability ranges from 0.228 to 0.361. Any H6 effect is expected to be bounded,
  and a negative result will not establish that denser behavior data are useless.
- H6 unit/config tests passed 19/19 together with the retained H4 and FiLM tests.
  Both smoke runs completed after preserving and correcting an initial candidate
  input-width failure. The clean candidate smoke retained shared parameters,
  per-intersection GAE, identity-initialized FiLM, fixed routes, and signal-only
  control.

## H6 screening result

- H6 completed all six frozen 50-episode runs on paired seeds 111/112/113 with
  no failed run or harmful runtime error. Shared-DBH-FiLM-PPO beat Shared-PPO-LC
  on queue in seeds 112 and 113 but lost seed 111, satisfying the preregistered
  2/3 screening-win rule.
- Mean paired improvements were 0.150% queue, 0.014% travel time, 0.872% delay,
  and -0.008% throughput. All mean guardrails pass, and all three candidate logs
  contain nonzero reliability and FiLM scale/shift diagnostics.
- The effect is very small and seed 111 degraded queue by 3.048%; the frozen 10%
  target was not met. H6 therefore has screening eligibility only, not confirmed
  evidence of a useful behavior-conditioning gain.
- H6 advances without tuning to independent 200-episode seeds 121/122/123. Its
  confirmation still requires at least 10% mean queue reduction, at least 2/3
  queue wins, and the original one-percent guardrails.

## H6 independent confirmation result

- H6 completed all six frozen 200-episode runs on independent seeds 121/122/123.
  Shared-DBH-FiLM-PPO reduced queue in all 3/3 paired seeds, with zero failed run,
  harmful runtime error, or behavior-diagnostic failure.
- Mean paired improvements were 1.524% queue, 0.139% travel time, -0.517% delay,
  and 0.004% throughput. The travel-time, delay, and throughput guardrails all
  passed. The negative delay value means a small mean delay degradation, retained
  without reinterpretation.
- The frozen 10% mean queue target did not pass. H6 is therefore rejected under
  the preregistered confirmation rule, while its small reproducible 3/3 queue
  direction is retained as evidence that behavior context is not entirely inert.
- H6 does not justify tuning its FiLM scale, width, seeds, or threshold after the
  result. Sparse effective behavior coverage remains a central limitation: only
  15/64 audited intersection-time queries had nonzero reliability.

## Direction after H6 confirmation

- H7 tests a preregistered orthogonal mechanism: a zero-initialized,
  reliability-gated behavior residual added directly to the shared actor's phase
  logits. The shared H4 control backbone and critic remain unchanged.
- The hypothesis is mechanistic rather than a broad hyperparameter search. Hidden
  FiLM may attenuate sparse context before phase selection; H7 tests whether direct
  action-logit conditioning makes that context more usable.
- H7 uses screening seeds 131/132/133 and independent confirmation seeds
  141/142/143. No H6 result seed is reused. The same 10% queue threshold, 2/3
  paired-win rule, one-percent guardrails, and no-error requirement remain frozen.
- H7 has been selected and frozen but not implemented or launched. Entry tests
  must prove exact baseline equality at initialization and under zero-reliability
  fallback before any screening run is allowed.

## H7 implementation and entry checks

- H7 implements only the frozen actor-logit mechanism. Its H4 control actor and
  control-only critic are unchanged; a width-32 behavior head adds
  `reliability * residual_logits` to the actor output. The residual output is zero
  initialized and the critic never reads behavior context.
- Twenty H4/H6/H7 and frozen-decision tests pass. They verify initial equality,
  exact fallback after residual parameters change, nonzero observed-context
  gradients, behavior-independent critic output, shared networks, separate
  rollout buffers, per-intersection GAE, fixed seeds, and experiment boundaries.
- The pre-run config/source/job audit passes 115 checks. The two seed-131 smoke
  runs completed with identical final metrics and no harmful runtime error, as
  expected for the zero-initialized candidate.
- The short smoke did not fill the PPO rollout buffer and is not effectiveness
  evidence. H7 screening remains responsible for demonstrating nonzero learned
  residuals under observed context and exact zero residual under fallback. The
  analyzer requiring those diagnostics was frozen before screening launch.

## H7 screening result

- H7 completed all six frozen 50-episode runs on paired seeds 131/132/133 with
  no failed run or harmful runtime error. Runtime diagnostics confirm nonzero
  observed reliability-conditioned residual logits and exact zero fallback
  residuals, so the mechanism was active rather than silently bypassed.
- Shared-DBH-LogitResidual-PPO beat Shared-PPO-LC on queue in only seed 132.
  Mean paired improvements were -0.733% queue, -0.159% travel time, -0.947%
  delay, and -0.015% throughput. The one-percent mean guardrails and mechanism
  diagnostics pass, but the frozen 2/3 queue-win gate fails.
- H7 is rejected at screening and will not use seeds 141/142/143. Direct actor
  action-logit conditioning does not provide a stable benefit with the current
  sparse real-observed context.

## Direction after H7 screening

- H8 tests critic-only behavior conditioning. H6 jointly conditioned actor and
  critic and retained a small confirmed directional gain, whereas H7 actor-only
  conditioning failed. Conditioning only the value function is the remaining
  causal-location decomposition before changing the behavior-data regime.
- H8 keeps the exact H4 actor behavior-blind and adds identity-initialized,
  reliability-aware FiLM only to the shared critic. Success would support
  behavior-aware value estimation, not direct behavior-adaptive phase selection.
- Screening seeds 151/152/153 and confirmation seeds 161/162/163 are frozen
  before implementation. If H8 fails, the next outer-loop pivot should address
  behavior information support through synchronized dynamic behavior scenarios,
  not continue post-result tuning of sparse-context fusion layers.

## H8 screening result

- H8 completed all six frozen 50-episode runs on paired seeds 151/152/153 with
  no failed run or harmful runtime error. Critic-only FiLM diagnostics were
  nonzero under observed context, finite value diagnostics were recorded, and
  fallback value shift was exactly zero in all candidate runs.
- Shared-DBH-Critic-FiLM-PPO reduced queue in only seed 153. Mean paired
  improvements were 0.007% queue, 0.022% travel time, 0.117% delay, and
  effectively 0.000% throughput. Guardrails and critic diagnostics pass, but
  the frozen 2/3 paired queue gate fails.
- H8 is rejected at screening. Confirmation seeds 161/162/163 are not
  authorized. Critic-only conditioning does not rescue the currently sparse
  15-minute behavior context.

## Direction after H8 screening

- H9 is a controlled information-support upper-bound test, not another FiLM
  scale or fusion-location retune. It reuses the exact H6 shared FiLM mechanism
  but supplies current intersection-local vehicle-type composition from the
  simulator at the same decision step.
- Baseline and candidate use the same frozen spatially heterogeneous typed route,
  with unchanged vehicle IDs, departure times, OD, and route edges. Only the
  candidate reads the current type-composition state; no future state, reward,
  route, or outcome information is permitted.
- H9 uses screening seeds 171/172/173 and independent confirmation seeds
  181/182/183. It remains unimplemented and unauthorized until a frozen source
  audit, exact-fallback tests, at least 0.50 non-fallback coverage, at least
  12/16 observed intersections, and paired smoke all pass.
- A positive H9 result would motivate a deployable external behavior estimator;
  it would not make the SUMO vType oracle a publishable deployed method.

## H9 implementation and pre-run audit

- H9 now implements a read-only online vType provider that inspects only the
  vehicles currently present on each signalized intersection's incoming lanes.
  The only simulator calls are `lane.getLastStepVehicleIDs` and
  `vehicle.getTypeID`; outgoing lanes, future departures, routes, rewards,
  returns, and evaluation metrics are not read.
- The candidate subclasses the exact H6 shared FiLM PPO implementation. The
  H6 actor, critic, identity initialization, optimizer, pooled rollouts,
  per-intersection GAE, signal action, and Scheme A reward remain unchanged.
  Baseline and candidate are paired on the same audited typed route.
- Eleven H9/H6 unit tests pass, including incoming-lane isolation, exact uniform
  fallback with zero reliability, strict unknown-vType failure, read-only API
  use, H6 initialization equality, frozen seeds, and signal-only boundaries.
- The frozen pre-run audit passes all 140 checks. The route, vType, vehicle
  profile, and H9 protocol hashes match their preregistered values. This pass
  authorizes only the 300-step coverage probe and paired seed-171 smoke.
- The entry-gate analyzer was frozen before smoke. It requires all three labels,
  at least 12 observed intersections, at least 0.50 non-fallback queries,
  temporal and spatial variation, no unknown vTypes, and no harmful runtime
  error. It explicitly does not compare smoke effectiveness.
- Before any 50ep launch, a protocol-compliance review found that runtime logs
  did not explicitly expose the frozen count-reconciliation check, although the
  provider calculation and unit test already reconciled those counts. The
  provider and entry gate were amended to require every query to satisfy
  `recognized + unknown = deduplicated incoming vehicle IDs`. The initial smoke
  is retained as audit history and must be rerun under the stricter logged gate.
- H9 also adds a read-only runtime diagnostic that compares the learned actor
  and critic against their own control-only paths. The screening analyzer
  requires nonzero observed-context shifts and exact zero fallback shifts in
  every candidate seed. This diagnostic does not enter the policy loss or
  change action selection.
- The complete H9 screening/confirmation analyzer is frozen before any 50ep
  launch. Screening keeps the 2/3 queue-win rule and one-percent travel-time,
  delay, and throughput guardrails; confirmation additionally requires the
  preregistered 10% mean queue reduction.

## H9 screening result

- H9 completed all six frozen 50-episode runs on paired seeds 171/172/173 with
  no failed run or harmful runtime error. Provider diagnostics reconciled every
  query, observed all three labels and all 16 intersections, and recorded about
  99.7% non-fallback decisions in each candidate run.
- The learned H6 FiLM path was active: candidate runs recorded nonzero actor
  shifts of 0.041--0.070 and critic shifts of 1.715--2.328, while uniform
  fallback shifts remained exactly zero. The null result is therefore not a
  silent-provider or bypassed-conditioning failure.
- `Shared-DBH-OnlineVType-FiLM-PPO` reduced queue in only seed 173. Mean paired
  improvements were 0.053% queue, 0.012% travel time, -0.475% delay, and 0.023%
  throughput. Guardrails and diagnostics passed, but the frozen 2/3 queue-win
  gate failed.
- H9 is rejected at screening and confirmation seeds 181/182/183 are not
  authorized. Dense synchronized local type composition does not rescue the H6
  state/fusion pairing under this controlled upper-bound test. This narrows the
  likely bottleneck away from behavior-data sparsity alone.

## Direction after H9 screening

- H10 tests a phase-structured pressure residual on the strongest frozen
  `Shared-PPO-LC` backbone. It does not add behavior input and does not retune
  H6/H7/H8/H9 fusion layers.
- The candidate adds one zero-initialized shared learnable scalar times an
  action-specific incoming-minus-linked-outgoing pressure vector to actor logits.
  The critic, PPO objective, Scheme A reward, fixed OD/routes, and signal-phase
  action space remain unchanged.
- H10 is distinct from H1's broad advanced-state concatenation and from
  PressLight's DQN/reward setup. It tests whether a minimal transportation-aware
  action prior is the missing control inductive bias before any further behavior
  interaction is considered.
- Screening seeds 191/192/193 and independent confirmation seeds 201/202/203 are
  frozen. H10 is selected and protocol-frozen but remains unimplemented and
  unauthorized until all topology, source, numerical, unit, probe, smoke, and
  frozen-analyzer entry gates pass.

## H10 implementation and pre-run audit

- Implemented a read-only phase-pressure provider that uses only current
  `lane_count` and static per-action controlled links. Incoming and linked
  outgoing lanes are deduplicated within each phase, malformed or duplicated
  topology fails closed, and normalization is frozen as per-intersection
  max-absolute scaling with a denominator floor of one.
- Implemented `Shared-PressureResidual-PPO` as the exact H4 shared actor backbone
  plus one zero-initialized shared scalar multiplying the action-specific pressure
  vector. The critic discards pressure, and action-time pressure is cached with
  the old action probability to preserve PPO rollout alignment.
- Froze smoke/screen/confirmation configs, the paired job runner, entry gate, and
  complete screen/confirmation analyzer before observing smoke output. The analyzer
  keeps the 2/3 queue-win screen gate, one-percent guardrails, mechanism checks,
  and the independent 10% confirmation criterion.
- Forty-four H10 and H4/H7/H8/H9 regression tests pass. The H10 pre-run audit
  passes 168/168 checks, including route/network hashes, signal-only boundaries,
  exact zero-alpha baseline equality, nonzero alpha gradient, critic independence,
  read-only pressure access, frozen job matrices, and implementation hashes.
- This pass authorizes only the paired seed-191 one-episode, 300-step smoke at
  max_parallel=1. Screening remains unauthorized until the frozen entry gate
  observes finite nonconstant pressure at at least 12 intersections, at least two
  preferred phases, clean completion, and baseline provider isolation.

## H10 paired smoke and entry gate

- The paired seed-191 smoke completed 2/2 runs to episode 1 with 300 train/test
  steps, no failed run, and no harmful runtime error. Both logs confirm fixed
  route paths and signal-only control; the baseline contains no H10 pressure
  provider or residual marker.
- The frozen entry gate passes 24/24 checks without comparing smoke effectiveness.
  The candidate produced 48 logged snapshots across all 16 intersections; all
  16 had finite, action-nonconstant pressure, and the observed preferred-phase
  union was `[0, 1, 2, 3]`.
- Every pressure snapshot used the preregistered max-absolute normalization and
  reported read-only access. No normalization, topology, residual scale, seed,
  threshold, or metric was changed after the probe.
- H10 screening on frozen paired seeds 191/192/193 is now authorized at
  max_parallel=2. Confirmation seeds 201/202/203 remain unauthorized.

## H10 screening result

- H10 completed all six frozen 50-episode runs on paired seeds 191/192/193 with
  no failed run or harmful runtime error. The controller and all `run.py`
  processes exited normally, and the post-run static audit still passed all
  168 checks.
- The mechanism was active rather than bypassed. Every candidate seed recorded
  finite, action-nonconstant phase pressure at all 16 intersections, preferred
  phases covered `[0, 1, 2, 3]`, and the learned residual coefficient became
  nonzero.
- `Shared-PressureResidual-PPO` lost queue in all three paired seeds. Mean paired
  improvements were -1.112% queue, -0.062% travel time, -1.187% delay, and
  -0.019% throughput. The delay guardrail also failed.
- H10 is rejected at the frozen screening gate. Confirmation seeds 201/202/203
  remain unauthorized. The result rules out this simple phase-pressure logit
  residual on the H4 backbone; it does not rule out all topology-aware control.

## Direction after H10 screening

- H11 tests one-step causal lane-count change on the exact H4 shared PPO
  backbone. It targets temporal partial observability rather than another
  behavior-fusion location, pressure prior, reward, or action change.
- The candidate preserves the current H4 observation and adds only
  `clip((x_t - x_(t-1)) / 20, -1, 1)`. Actor and critic temporal columns are
  zero-initialized while all existing H4 parameters must initialize identically.
- Screening seeds 211/212/213 and independent confirmation seeds 221/222/223
  are frozen. H11 is selected and protocol-frozen but remains unimplemented and
  unauthorized until all source, unit, hash, probe, smoke, mechanism, baseline
  isolation, and frozen-analyzer gates pass.
- Primary-source literature motivates testing temporal information under partial
  observability, but no recurrent or transformer architecture is authorized.
  The minimal delta test is chosen to keep the next result easy to falsify and
  interpret after the broad H1 state expansion failed.

## H11 implementation and static entry audit

- Implemented `Shared-TemporalDelta-PPO` with one causal bounded lane-count
  difference. The action-time delta is idempotently cached across separate action
  and probability calls, stored with the old probability, and advanced only in
  `remember`; episode reset removes all temporal history.
- Actor and critic preserve the exact H4 control path and add separate logical
  first-layer delta columns initialized to zero. Unit tests verify exact initial
  output equality and nonzero gradient flow to both new column sets.
- Smoke, screening, and confirmation job matrices, configs, entry gate, and the
  complete screen/confirmation analyzer were frozen before any runtime probe.
- H4/H10/H11 regression tests pass 34/34. The H11 pre-run audit passes 177/177
  checks, including implementation hashes, frozen seeds, fixed route/network
  hashes, causal cache ordering, baseline isolation, and signal-only boundaries.
- This pass authorizes only the paired seed-211 one-episode, 300-step smoke at
  max_parallel=1. Screening and confirmation remain unauthorized.

## H11 initial smoke entry-gate failure

- The first paired smoke completed 2/2 without harmful errors. The causal delta
  probe passed at all 16 intersections and included finite, nonconstant positive
  and negative changes.
- The entry gate failed only because actor/critic temporal-column diagnostics
  were absent. The inherited `update_interval=1024` cannot be reached by roughly
  30 transitions per intersection in the 300-step smoke; the candidate log
  confirmed `q_loss=0.0`.
- This is a probe-design inconsistency, not an effectiveness result. No paired
  smoke metric comparison was performed, and the original smoke and failed gate
  are retained.
- Amendment 1 gives both smoke methods `update_interval=16` only for integration
  probing. Formal 50/200ep configurations and every hypothesis/effectiveness
  rule remain unchanged. All affected files must be refrozen before rerun.

## H11 smoke Amendment 1 refrozen

- Refroze both smoke configurations with the same `update_interval=16` probe
  override. The H11 intervention, formal 50/200ep optimizer settings, seeds,
  metrics, thresholds, reward, action, OD, and route paths remain unchanged.
- The amended H11 static audit passes 181/181 checks, including the manifest
  hashes and the requirement that only smoke configs carry the probe override.
- The combined H4/H10/H11 regression suite passes 34/34 with only the existing
  nonfatal YAML-loader file-handle warnings. A fresh paired seed-211 smoke is
  authorized at max_parallel=1; screening and confirmation remain unauthorized.

## H11 amended smoke and entry gate

- The fresh paired seed-211 smoke completed 2/2 runs with no failed run or
  harmful runtime error. The frozen route, signal-only control, reward, action,
  and baseline-isolation checks passed.
- The unchanged entry gate passes 30/30 checks and records
  `effectiveness_compared=false`. All 16 intersections showed finite,
  nonconstant causal deltas with positive and negative changes.
- The actor and critic temporal-column norms became 0.072793096 and 0.084511861,
  confirming that the smoke now exercises optimizer updates. The post-smoke
  static audit still passes 181/181 checks.
- H11 screening on paired seeds 211/212/213 is authorized at max_parallel=2.
  Independent confirmation seeds 221/222/223 remain unauthorized.

## H11 screening result

- H11 completed all six frozen 50-episode runs with no failed run, harmful runtime
  error, process residue, or boundary violation. The post-run static audit still
  passes 181/181 checks.
- The causal temporal mechanism remained active: every candidate seed observed
  finite nonconstant positive and negative deltas at all 16 intersections, and
  actor/critic temporal columns learned nonzero weights.
- `Shared-TemporalDelta-PPO` won queue in only seed 211. Mean paired improvements
  were -0.748% queue, -0.118% travel time, -0.220% delay, and +0.057% throughput.
  Guardrails passed, but the preregistered 2/3 queue-win gate did not.
- H11 is rejected at screening. Confirmation seeds 221/222/223 remain unauthorized.
  The result rules out this one-step local temporal-delta augmentation on the H4
  backbone; it does not rule out all temporal models.

## Direction after H11 screening

- H12 tests a training-only centralized critic with one synchronized elementwise
  global-mean state. The actor remains the exact local H4 policy, so decentralized
  signal actions and the deployment interface are unchanged.
- H12 is orthogonal to H8's sparse external behavior-conditioned critic: its context
  is dense endogenous network traffic synchronized at every rollout index.
- Screening seeds 231/232/233 and independent confirmation seeds 241/242/243 are
  frozen. No attention, graph, recurrence, reward/action/route change, or behavior
  input is authorized.
- H12 is selected and protocol-frozen but unimplemented. Smoke, screening, and
  confirmation remain unauthorized until source, unit, hash, mechanism, isolation,
  boundary, and frozen-analyzer gates pass.

## H12 implementation and static entry audit

- Implemented `Shared-CentralizedCritic-PPO` on the exact H4 parameter-shared
  actor. The actor consumes only each intersection's local state; the candidate
  critic receives the local state plus a synchronized elementwise mean of all
  16 linked local states at the same rollout index.
- The H4 local critic modules are reused exactly. Only the added global-context
  first-layer columns are new and zero-initialized, preserving the initial H4
  value function. Current and next global contexts are built separately, and
  GAE is computed per intersection before rollout pooling.
- Frozen smoke, screening, and confirmation configs, a resumable paired runner,
  mechanism-aware entry gate, complete analyzer, tests, and implementation
  hashes were created before any H12 runtime result.
- All 11 H12-specific tests pass. The pre-run audit passes 214/214 checks,
  including protocol, route/network and implementation hashes, configuration
  inheritance, job matrices, actor isolation, synchronized aggregation, and
  signal-only boundaries.
- This authorizes only the paired seed-231 one-episode, 300-step smoke at
  max_parallel=1. Screening seeds 231/232/233 and confirmation seeds
  241/242/243 remain unauthorized until their independent frozen gates pass.

## H12 smoke and entry gate

- The paired seed-231 smoke completed 2/2 runs with no failed run, harmful
  runtime error, or residual worker. Smoke effectiveness was not compared.
- The unchanged entry gate passes 29/29 checks. The synchronized context used
  all 16 linked intersections, was finite and nonconstant, and retained the
  frozen elementwise-mean aggregation.
- The candidate critic's added global-column norm became 0.165200084 and its
  measured value shift was 0.024405360 after the smoke update. The actor remained
  local-only, and the baseline log contained no H12 context or critic marker.
- The post-smoke static audit remains 214/214 PASS, and the combined
  H4/H10/H11/H12 regression suite passes 45/45. This authorizes the frozen
  H12 50ep screen on seeds 231/232/233 at max_parallel=2. Confirmation remains
  unauthorized.

## H12 screening result

- H12 completed all six frozen 50-episode runs with no failed run, harmful
  runtime error, process residue, or boundary violation. The post-run static
  audit still passes 214/214 checks.
- Shared-CentralizedCritic-PPO won queue on seeds 231 and 232 but lost on seed
  233. Mean paired improvements were +0.131% queue, +0.080% travel time,
  +0.919% delay, and -0.090% throughput.
- The synchronized global context remained finite and nonconstant across all
  candidate seeds, all 16 intersections were represented, global critic columns
  learned nonzero weights, and actor/baseline isolation passed.
- H12 passes the preregistered 2/3 screening gate and one-percent guardrails but
  does not meet the aspirational 10% queue target. It is a weak screening signal,
  not validated superiority.
- The untouched 200ep confirmation seeds 241/242/243 are authorized under the
  frozen protocol. No parameter, seed, threshold, metric, route, reward, or
  action change is permitted.

## H12 independent confirmation result

- H12 completed all six independent 200-episode runs on seeds 241/242/243 with
  no failed run, harmful runtime error, residual process, or signal-control
  boundary violation. The post-run static audit still passes 214/214 checks.
- The candidate lost the queue comparison in all 0/3 paired seeds. Mean paired
  improvements were -1.496% queue, -0.071% travel time, -1.157% delay, and
  +0.026% throughput. The travel/delay guardrails fail.
- The mechanism was active: all candidate seeds used finite, nonconstant context
  from all 16 intersections, learned nonzero global critic columns, retained a
  local-only actor, and kept the H4 baseline isolated.
- H12 is rejected after independent confirmation. The result is evidence against
  this dense network-wide mean supplied only to the critic, not against every
  centralized-training or graph-coordination method.

## Direction after H12 confirmation

- H13 tests a minimal one-hop topology-local context in both actor and critic on
  the exact H4 parameter-shared backbone. It is selected because H4/H6 retain
  small confirmed directional gains while H12 shows that unstructured global
  context is harmful.
- H13 uses a fixed degree-normalized neighbor mean, zero-initialized added input
  columns, and strict action-time/rollout-time consistency diagnostics. It does
  not use behavior input, graph attention, recurrence, reward coupling, routes,
  or future state.
- Smoke seed 251, screening seeds 251/252/253, and independent confirmation
  seeds 261/262/263 are frozen before implementation. No H13 run is yet authorized.

## H13 implementation and static entry audit

- Implemented `Shared-LocalNeighbor-PPO` on the exact H4 parameter-shared PPO
  backbone. A frozen, symmetric one-hop physical adjacency is read from the
  SUMO network, and each intersection receives the synchronized degree-normalized
  mean of its immediate neighbors in both actor and critic.
- Existing H4 local modules are reused. Only bias-free neighbor-context columns
  are added, initialized exactly to zero while preserving the random-number state,
  so candidate and baseline initially produce identical local outputs.
- The observed Changsha graph contains 16 intersections and 24 undirected
  one-hop links; all nodes have degree 2, 3, or 4. Current and next context are
  constructed separately, GAE remains per intersection, and the trainer hook is
  read-only and inert for the baseline.
- Smoke, screening, and confirmation configurations, the resumable runner,
  entry gate, complete analyzer, tests, and implementation hashes were frozen
  before runtime output. The combined regression suite passes 59/59 and the H13
  pre-run audit passes 237/237 checks.
- This authorizes only the paired seed-251 one-episode, 300-step smoke at
  `max_parallel=1`. Screening and confirmation remain unauthorized until their
  respective frozen gates pass.

## H13 paired smoke and entry gate

- The paired seed-251 smoke completed 2/2 runs with no failure, residual worker,
  or harmful runtime error. The entry gate intentionally did not compare smoke
  effectiveness.
- The unchanged entry gate passes 34/34 checks. Seven context snapshots confirm
  16 linked intersections, 24 stable undirected one-hop links, degree range 2-4,
  finite nonconstant neighbor context, and exact action/rollout context agreement.
- The actor and critic neighbor-column norms became 0.081230439 and 0.138954431;
  measured logit and value shifts were 0.002642639 and 0.013822855. The baseline
  log remained isolated from all H13 context markers.
- The post-smoke static audit still passes 237/237. H13 screening on frozen paired
  seeds 251/252/253 is authorized at `max_parallel=2`; independent confirmation
  seeds 261/262/263 remain unauthorized.

## H13 screening result

- H13 completed all six frozen 50-episode runs with no failed run, residual
  process, or actual harmful runtime error. The post-run static audit remains
  237/237 PASS.
- `Shared-LocalNeighbor-PPO` improved queue only on seed 252. Paired queue
  improvements on seeds 251/252/253 were -2.781%, +0.300%, and -1.158%.
  Mean improvements were -1.213% queue, -0.147% travel time, -1.662% delay,
  and +0.053% throughput.
- Local-neighbor diagnostics passed in every candidate run: 16 intersections,
  24 stable one-hop links, finite nonconstant context, exact action/rollout
  consistency, and learned nonzero actor/critic neighbor columns.
- The frozen analyzer's three harmful-error matches are false positives caused
  by its `action.*error` pattern matching the normal diagnostic field
  `action_rollout_context_max_abs_error=0`. The analyzer is retained unchanged;
  an explicit post-analysis audit records the correction. H13 still fails the
  frozen gate on 1/3 queue wins and the delay guardrail, so the correction does
  not alter the decision.
- H13 is rejected at screening. Confirmation seeds 261/262/263 remain unauthorized.

## Direction after H13 screening

- H14 tests one-layer causal GRU memory on the exact H4 shared PPO backbone.
  It asks whether learned local history can recover useful traffic evolution
  information after fixed one-step delta (H11) and concurrent spatial context
  (H12-H13) failed.
- Separate actor and critic GRUs use width 32 and zero-initialized residual heads.
  Hidden states are per intersection, reset each episode, and trained in contiguous
  16-step sequences without crossing intersection or episode boundaries.
- Smoke seed 271, screening seeds 271/272/273, and confirmation seeds 281/282/283
  are frozen. H14 is a behavior-blind backbone test; behavior conditioning may
  be reconsidered only if independent confirmation validates the backbone.
- H14 is protocol-frozen but unimplemented. No runtime stage is authorized.

## H14 implementation and static entry audit

- Implemented `Shared-Recurrent-PPO` on the exact H4 parameter-shared PPO
  backbone. Each intersection keeps separate actor and critic GRU states of
  width 32; zero-initialized bias-free residual heads preserve exact H4 logits
  and values before learning.
- Rollouts retain the pre-action hidden states used for old probabilities and
  values. GAE is computed separately by intersection and episode segment, and
  recurrent optimization uses contiguous sequences of at most 16 transitions
  without crossing intersections or episodes.
- Frozen smoke/screen/confirmation configurations, a resumable runner, complete
  analyzer, mechanism-only smoke gate, unit tests, and implementation hashes
  were created before runtime output. The H14 suite passes 13/13 tests and the
  pre-run audit passes 221/221 checks.
- Fixed OD, route hashes, Scheme A reward, signal-phase actions, and formal H4
  optimizer settings remain unchanged. Only the paired seed-271 smoke is now
  authorized at `max_parallel=1`; screening and confirmation remain locked.

## H14 paired smoke and entry gate

- The paired seed-271 smoke completed 2/2 runs with no failure, harmful runtime
  error, residual worker, or signal-control boundary violation. Smoke
  effectiveness was not compared.
- The frozen mechanism entry gate passes 35/35 checks. It observed 112 recurrent
  snapshots spanning all 16 intersections; hidden states were finite,
  nonconstant, reset by episode, and isolated by intersection.
- The actor and critic recurrent residual norms reached 0.023911465 and
  0.019240670, with nonzero logit and value shifts. Stored action-time hidden
  states agreed exactly with rollout hidden states, and observed sequences were
  capped at 16 without episode or intersection crossover.
- Baseline logs remained isolated from H14 markers, and the post-smoke static
  audit remains 221/221 PASS. Frozen 50ep screening seeds 271/272/273 are now
  authorized at `max_parallel=2`; confirmation remains unauthorized.

## H14 screening result

- All six frozen 50-episode runs completed with no failure, residual process,
  harmful runtime error, or fixed-route signal-control boundary violation. The
  post-run static audit remains 221/221 PASS.
- Shared-Recurrent-PPO improved queue only on seed 272. Paired queue changes on
  seeds 271/272/273 were -0.460%, +0.056%, and -2.330%. Mean changes were
  -0.911% queue, -0.175% travel time, -0.104% delay, and -0.098% throughput.
- Recurrent diagnostics passed for all candidate runs: all 16 intersections had
  finite nonconstant hidden histories, learned nonzero actor/critic residuals,
  exact rollout-hidden consistency, and no episode/intersection crossover.
  The baseline remained isolated, so the negative result is not a silent bypass.
- H14 fails the frozen 2/3 queue-win gate and is rejected. Independent
  confirmation seeds 281/282/283 remain unauthorized. The result weakens the
  hypothesis that generic local recurrence alone supplies the missing control
  information on this fixed-route setting.

## Direction after H14 screening

- The rebuilt evidence registry contains H1-H14 and no candidate satisfying the
  complete independent-confirmation success rule. H4 and H6 remain the only
  reproducible 3/3 directional gains, at +1.336% and +1.524% queue respectively.
- H15 tests partial parameter sharing on the exact H4 backbone. It retains one
  shared actor/critic trunk and pooled per-intersection PPO data, while adding a
  zero-initialized rank-4 actor and critic residual adapter per intersection.
- This is orthogonal to H10-H14: it changes sharing granularity, not observation,
  behavior data, spatial context, temporal context, reward, action, OD, or routes.
- Smoke seed 291, screening seeds 291/292/293, and independent confirmation seeds
  301/302/303 are frozen. H15 is unimplemented; no runtime stage is authorized.

## H15 implementation and static entry audit

- Implemented `Shared-PPO-LocalAdapters` with the exact H4 actor/critic trunks,
  one bias-free rank-4 actor adapter and one critic adapter per intersection, and
  zero-initialized adapter output projections.
- Pooled samples retain their intersection rank only for internal adapter routing.
  GAE remains separated by intersection before pooled advantage normalization and
  the PPO clipped objective is unchanged.
- The focused H15 suite passes 15/15 tests; the combined H4-H15 regression and
  evidence-registry suite passes 139/139. The frozen pre-run audit passes 231/231.
- Implementation/config/analyzer hashes were frozen before runtime output. This
  authorizes only the paired seed-291, one-episode, 300-step smoke at
  max_parallel=1. Screening and confirmation remain unauthorized.

## H15 paired smoke and entry gate

- The seed-291 baseline/candidate smoke completed 2/2 runs with no failure,
  harmful runtime error, residual process, or fixed-route signal-only violation.
  Smoke effectiveness was not compared.
- The unchanged entry gate passes 33/33 checks. All 16 intersections have distinct
  finite rank-4 actor/critic adapters, shared H4 trunks, read-only observations,
  and zero action/rollout/training adapter-routing error.
- After the smoke update, actor output-projection norms are at least 0.006097 and
  critic norms at least 0.003518; mean logit/value shifts are 0.000765/0.001964.
  Baseline isolation and the post-smoke 231/231 static audit pass.
- This authorizes H15 screening on frozen seeds 291/292/293 at max_parallel=2.
  Independent confirmation seeds 301/302/303 remain unauthorized.

## H15 screening result

- All six frozen 50-episode runs completed with no failure, residual process,
  harmful runtime error, or fixed-route signal-only boundary violation. Every run
  reached episode 50 with final test metrics, and the post-run audit remains
  231/231 PASS.
- `Shared-PPO-LocalAdapters` lost queue in all three paired seeds. Seed-level
  queue changes for 291/292/293 were -1.195%, -0.368%, and -0.869%. Mean changes
  were -0.811% queue, -0.072% travel time, -0.310% delay, and -0.075% throughput.
- Local-adapter diagnostics and baseline isolation passed, so the negative result
  is not a silent bypass. The frozen 2/3 queue-win gate fails; H15 is rejected and
  confirmation seeds 301/302/303 remain untouched.

## Direction after H15 screening

- The evidence registry now contains H1-H15 and still has no candidate satisfying
  the complete frozen independent-confirmation success rule. H6 remains the
  strongest retained confirmed direction at +1.524% queue with 3/3 paired wins.
- H16 isolates intersection-specific value estimation. It preserves the exact H4
  shared actor and critic trunk while replacing only the scalar critic output with
  one copied head per intersection.
- This directly removes H15's actor personalization and tests whether non-IID
  intersection value functions, rather than local policy capacity, are the useful
  degree of freedom. Smoke seed 311, screen seeds 311/312/313, and independent
  confirmation seeds 321/322/323 are frozen.
- H16 is selected and protocol-frozen but unimplemented. No H16 runtime stage is
  authorized.

## H16 implementation and static entry audit

- Implemented `Shared-PPO-LocalCriticHeads` with the exact H4 shared actor and
  critic trunk plus 16 copied scalar value heads routed by internal intersection
  rank. The policy, pooled update, per-intersection GAE, and global advantage
  normalization remain unchanged.
- Candidate actor outputs and values match H4 at initialization, while gradients
  reach the routed local value heads and optimizer parameters are deduplicated.
- The focused H16 suite passes 14/14 tests; the broader H4-H16 and evidence-
  registry regression suite passes 162/162. The frozen pre-run audit passes
  240/240 with unchanged OD, route hashes, reward, action, and signal-only
  boundaries.
- The implementation manifest and analyzer were frozen before runtime. Only the
  paired seed-311 one-episode, 300-step mechanism smoke is authorized;
  effectiveness comparison, screening, and confirmation remain unauthorized.

## H16 paired smoke and entry gate

- The seed-311 baseline/candidate smoke completed 2/2 runs with no failure,
  harmful runtime error, residual process, or fixed-route signal-only boundary
  violation. Smoke effectiveness was not compared.
- The frozen mechanism entry gate passes 31/31 checks. All 16 scalar value heads
  are finite, independently routed, updated from their copied initialization,
  and attached to the exact shared H4 actor and critic trunk.
- Mean/minimum head parameter changes were 0.038187/0.032377, inter-head
  divergence was 0.010032, and routed value dispersion was finite. The baseline
  log remained isolated from H16 markers, and the post-smoke static audit remains
  240/240 PASS.
- This authorizes only the frozen 50-episode screening on seeds 311/312/313 at
  max_parallel=2. Confirmation seeds 321/322/323 remain unauthorized.

## H16 frozen screening launched

- Launched the complete six-run paired screen on frozen seeds 311/312/313 with
  one controller and `max_parallel=2`. Initial status is 0 completed, 2 running,
  4 pending, and 0 failed.
- The two active runs are exact H4 baselines on seeds 311 and 312. Their startup
  markers confirm fixed OD and route path, signal-phase-only actions, Scheme A
  reward, disabled behavior input, and disabled guidance, rerouting, and dynamic
  assignment.
- Process counts match the status file and the initial harmful-runtime scan is
  empty. No partial effectiveness metric will be inspected; the frozen analyzer
  remains deferred until all six runs finish.

## H16 screening result

- All six frozen 50-episode runs completed with no failure, residual process,
  harmful runtime error, or fixed-route signal-only boundary violation. Every run
  reached episode 50 and emitted final test metrics; the post-run static audit
  remains 240/240 PASS.
- `Shared-PPO-LocalCriticHeads` improved queue on seeds 311 and 312 but lost on
  seed 313. Seed-level queue changes were +0.650%, +0.496%, and -0.271%; mean
  changes were +0.292% queue, +0.055% travel time, +0.371% delay, and effectively
  0.000% throughput.
- All candidate runs contained 17 aggregate diagnostics and 272 local-head
  snapshots. Sixteen finite heads learned and diverged with zero routing error,
  while baseline logs remained isolated, so the small effect is not a bypass.
- H16 passes the frozen 2/3 screening gate and all one-percent guardrails, but it
  is far below the independent 10% target. Only untouched confirmation seeds
  321/322/323 are authorized; screening evidence alone is not a validated result.

## H16 independent confirmation launched

- Launched the frozen six-run, 200-episode independent confirmation on untouched
  seeds 321/322/323 with one controller and `max_parallel=2`. Initial status is
  0 completed, 2 running, 4 pending, and 0 failed.
- The two active jobs are exact H4 baselines on seeds 321 and 322. Startup markers
  confirm fixed OD and route path, signal-phase-only actions, Scheme A reward,
  disabled behavior input, and disabled guidance, rerouting, and dynamic assignment.
- The evidence registry now tracks H1-H16 and marks H16 as the sole pending
  independent confirmation. Screening values remain excluded from validated
  ranking, and no partial confirmation metric will be inspected.

## H16 independent confirmation result

- All six frozen 200-episode runs completed on untouched seeds 321/322/323 with
  no residual process, harmful runtime error, or fixed-route signal-only boundary
  violation. The post-run source/config audit remains 240/240 PASS and the
  preregistered analyzer hash remained unchanged before analysis.
- `Shared-PPO-LocalCriticHeads` reduced queue on seeds 321 and 323 but lost on
  seed 322. Paired queue changes were +0.227%, -0.775%, and +1.237%; mean queue
  improvement was +0.230% with +0.462% delay improvement, +0.057% throughput
  improvement, and -0.039% travel-time improvement.
- Local-head diagnostics, baseline isolation, guardrails, and runtime boundaries
  all passed. The mechanism was active, but the independent effect is far below
  the frozen 10% target. H16 is rejected and all negative runs are retained.

## Outer-loop synthesis after H16 and H17 selection

- H4 remains the strongest structural pivot: parameter sharing produces a
  reproducible directional benefit, but no candidate has met the independent
  target. H6 is still the strongest confirmed directional behavior-conditioned
  candidate at +1.524% queue improvement, not a validated 10% success.
- Global behavior fusion, added context, generic recurrence, centralized or
  localized critic capacity, and partial parameter sharing have not produced a
  large robust effect. Another scale, width, seed, or fusion-location retune is
  not justified by the evidence.
- H17 is selected to test the remaining representation-level interaction:
  current behavior type counts aligned to the incoming lanes served by each
  phase. It combines H9's synchronized controlled type support with action
  structure, while retaining the exact H4 critic, reward, action, OD, and route
  boundaries.
- H17 is protocol-frozen only. No implementation or experiment is authorized
  until topology, provider, exact-initialization, mechanism-probe, smoke, and
  frozen-analyzer entry gates pass.

## H17 frozen implementation and static entry audit

- Implemented the frozen current-step phase-aligned vType provider and the
  `Shared-PhaseBehaviorResidual-PPO` candidate without changing world, trainer,
  route, action, reward, demand, or vehicle-profile files. The baseline remains
  exact controlled-scenario `Shared-PPO-LC`.
- The candidate copies the exact H4 actor and critic, leaves the critic
  control-only, and adds one shared `Linear(4,16) -> ReLU -> Linear(16,1)` actor
  residual whose final layer is exactly zero at initialization.
- Provider tests verify strict current `getLastStepVehicleIDs`/`getTypeID`
  reads, per-action lane and vehicle deduplication, all-zero empty rows, strict
  type failure, and no mutating SUMO call. Model tests verify exact initial
  actor/value equality, critic behavior independence, and a nonzero gradient
  path through the zero-initialized final layer.
- Focused H17 tests pass 17/17; the broader H4-H17 and evidence-registry suite
  passes 181/181. The frozen pre-run audit passes 220/220, including route and
  profile hashes, 9,310/9,310 route equivalence, config boundaries, job matrices,
  complete-batch-only analysis, and the independent 10% confirmation rule.
- The implementation manifest and complete-batch analyzer are frozen. Only the
  paired seed-331 one-episode, 300-step smoke/mechanism probe is authorized;
  50ep screening and 200ep confirmation remain unauthorized.

## H17 paired smoke and mechanism entry gate

- The first telemetry pass completed 2/2 without a runtime or boundary failure,
  and its aggregate update already showed 16/16 observed and nonconstant
  intersections plus all three behavior labels. The query logger emitted only
  initialization snapshots, so the temporal/spatial details required by the
  preregistered gate were unavailable. This run is retained under
  `dbh_redesign_h17_smoke_v1_telemetry_failed_20260902_1013`; no smoke
  effectiveness comparison was made.
- Added only aggregate telemetry fields already maintained by the provider;
  no feature, scale, network, seed, reward, action, route, optimizer, or gate
  threshold changed. Re-froze the implementation and analyzer, repeated all
  static checks, and reran the same mechanism-only paired smoke.
- The final paired smoke completed 2/2 with zero harmful errors and no residual
  process. The entry gate passes 26/26: all 16 providers were observed, at least
  12 had nonconstant action tensors, temporal and spatial variation were present,
  all three labels were observed, reconciliation/unknown-type counts were zero,
  the residual became nonzero, and the H4 baseline log remained isolated.
- Post-telemetry focused tests pass 18/18, the broad H4-H17/evidence regression
  passes 182/182, and the static audit remains 220/220. This authorizes only the
  frozen 50ep screen on seeds 331/332/333 at max_parallel=2; confirmation remains
  unauthorized.

## 2026-09-05: Publication-readiness review and metric provenance blocker

- User requested progress and a candid top-journal/optimality assessment. This
  inspection did not launch training or modify algorithms, inputs, or protocols.
- Ubuntu-20.04 was Stopped; no native Python/SUMO/controller process was found.
  H17 final smoke is 2/2 complete and the entry gate passes, but the expected
  screening directory/status/controller output is absent. Six screening runs
  remain a plan, not an observed initialized queue or completed batch.
- H1-H16 screening status tables contain 90 completed 50ep runs. Independent
  H4/H5/H6/H12/H16 confirmation contains 30 completed 200ep runs. No candidate
  passed its full frozen confirmation rule. H6 retains +1.523941% paired mean
  queue improvement (3/3 wins), not validated 10% success or global optimality.
- NEW BLOCKER: the 7F parser selects the final training episode, not the later
  Final Travel Time test line. All 18 original 7E logs have a Final line and all
  18 old summary metric tuples differ from it. 7G-B re-parses Final metrics,
  while 7G-D real_observed copies 7F training metrics. Old real_observed advantage,
  placebo/ablation summaries, and downstream manuscript claims require a
  versioned consistency repair before reuse; preserve all originals.
- At the common final-test endpoint, PPO has lower mean travel time, queue,
  and delay than DBH-DRL(PPO) for the reused 7E scenario; DBH-DRL(PPO) has only
  higher throughput. Do not repeat the old real_observed advantage as established.
- Rechecked all 30 independent confirmation rows against their source logs:
  all match Final metrics and have episode:200/200. The newly identified 7F
  extraction defect is not observed in those five confirmation batches.
- Review: outputs/behavior_signal_summary/dbh_redesign_progress_review_20260905/
  progress_and_publication_review.md. Publication readiness is insufficient;
  metric repair and fair-comparison audit take priority over a new efficacy claim.

## 2026-09-05: H18 behavior-conditioned queue dynamics prototype

- USER requested model/algorithm redesign after modest benefits. AI selected
  BAQD-PPO (H18): current phase-aligned type composition conditions a shared
  next-queue predictor; predictions produce a bounded actor-logit bias. This is
  an unvalidated research candidate, not evidence that ten-percent gains exist.
- Predictor fitting uses only executed-action next-queue targets. Targets are
  temporally later and separate from policy inputs; PPO cannot backpropagate
  through predictions. The original H4 actor/critic are exact at initialization,
  the critic stays control-only, and a rejected prediction update restores Adam,
  parameters and action-support counts. Environment reward and actions are unchanged.
- Four controls isolate the new predictor from behavior information: H4 base,
  traffic-only AQD-PPO, aligned BAQD-PPO and within-snapshot shuffled BAQD-PPO.
  Every method uses the same frozen typed routes, demand, network and dynamics.
- 4/4 seed-351, 1ep/300-step smoke runs completed sequentially, with zero harmful
  errors. H18 tests pass 26/26; the broader DBH unittest selection passes 224/224.
  All 23 H17 frozen implementation files remain unchanged. No formal batch launched.
- Snapshot diagnostics show zero type reads for count-only, 335 for aligned,
  and 335 reads / 190 changed labels for shuffled. All three predictors updated
  once on 256 transitions. These are wiring checks, not predictive validity.
- Smoke final test tuples are identical. First pre-fit normalized queue MSE is
  0.412224 versus persistence 0.005723. No trained prediction/control advantage
  follows from this smoke; do not tune the mechanism based on these smoke outcomes.
- Launcher output metadata originally missed the sumo_ prefix. Original statuses
  were backed up, and paths corrected with the existing logger helper without
  reruns, changing metrics, moving outputs, or changing completion status.
- H17 is deferred, not efficacy-rejected. H18 formal entry still requires a common
  held-out predictive check, adequate phase-level placebo perturbation, and a frozen
  complete-batch final-test analyzer. The historical 7F endpoint blocker remains.
- Artifacts: experiments/h18-behavior-queue-dynamics/protocol.md;
  outputs/behavior_signal_summary/dbh_redesign_h18_smoke/redesign_report_cn.md;
  outputs/behavior_signal_summary/dbh_redesign_h18_smoke/smoke_audit.json.

## 2026-09-06: Versioned final-test repair and next predictive gate

- Continuation implemented a strict endpoint repair utility, seven extraction /
  pairing / duplicate tests, and a pre-data predictive-gate protocol. Broad DBH
  regression now passes 231/231; no new simulation or training ran in this continuation.
- Re-extracted 18 7F rows and 45 7G-D rows from source Final lines. All 18 old 7F
  tuples change; only the nine 7G-D real_observed reuse tuples change. All 36
  synthetic metric tuples match. All 57 hashed source files remain unchanged.
- Important additional provenance issue: three synthetic logs each contain two
  completed episode-200/Final records at distinct times and runner/extra-worker
  start markers. Affected: calm BG-PPO seed44, spatial BG-PPO seed44, spatial PPO
  seed42. Every repeated Final tuple is identical at log precision. Default strict
  extraction stopped first; an explicit numerical-only identical-repeat option
  records both line numbers and an execution-provenance caveat. No best-run
  selection or extra seed count is allowed; checkpoint provenance still needs review.
- Corrected paired queue gains DBH-DRL(PPO) vs PPO: real_observed -0.101014%
  (1/3 wins), aggressive +0.363447% (2/3 wins). Core composite rank favors PPO
  in four scenarios and DBH-DRL(PPO) only in aggressive, with small effect size.
  Prior broad real_observed benefit is not supported by this endpoint.
- Repair v1 is numerical evidence with an execution caveat, not paper clearance.
  DQN/PressLight endpoint audit and manuscript/figure propagation remain pending.
- H18 common predictive protocol v1 is registered before data: six simulation
  traces, train seeds 401/402/403, held-out 411/412/413; matched predictor seeds
  501/502/503. Same-state count/aligned/shuffled and persistence comparisons,
  per-trajectory scoring and explicit MSE entry thresholds are recorded. Dataset,
  collector and evaluator are NOT yet produced; no predictive gain is claimed.
- Outputs: outputs/behavior_signal_summary/final_test_endpoint_repair/v1/;
  experiments/h18-behavior-queue-dynamics/predictive_gate_protocol_v1.md.
- 2026-09-06 H18 predictive gate EXECUTED: six 3600-step trajectories, 17280 training and 17280 held-out rows; count/aligned/shuffled predictors, three paired model seeds, four epochs, nine fits retained. Independent replay verified all 27 checkpoint/held-out combinations and three persistence scores. Numerical gate FAIL: aligned MSE gain vs count +0.600989% (3/3, below registered 1%); vs shuffled -0.805412% (0/3). Persistence gain +65.617229% is NOT a traffic-control improvement or unique behavior benefit. H18 long control training remains disabled.
- Computational structure/replay PASS does not imply physical validity: the six traces accumulate 5033-5208 vehicle teleport starts and 10066-10414 collision-related vehicle involvements each. These are summed per-step vehicle counts, NOT independent crashes or unique vehicles. All 9310 scheduled vehicles depart in each trace. Warnings are suppressed in the existing simulator configuration, so harmless log grep did not certify safety.
- Post-run characterization of the unchanged World method confirms yellow preparation is bypassed after the timer exceeds the yellow duration. Also loaded aggressive tau=0.8s is below the 1s simulation step, a documented SUMO collision risk, not a proved sole cause. The phase-after dataset field is an Intersection cache, not a full engine light-state trace. Preserve the numerical FAIL, flag physical validity, and prioritize an isolated safety protocol with direct engine phase/event logging before any further control training or publication claim. Do not infer that all behavior information is intrinsically useless.
- New evidence: outputs/behavior_signal_summary/dbh_redesign_h18_predictive_gate/v1/ (decision.json, independent_verification.json, execution_summary_cn.md, signal_execution_safety_audit.json). Original model/world/route/profile files and preregistration remained unchanged; no 50ep/200ep run was launched.

## 2026-09-07: S1-S4 signal-execution safety resolution

- S1 completed all twelve randomized-action trajectories, but independent review
  found that the strict branch produced all-red preparation states rather than
  generated yellow states. Its original numerical pass is retained but the
  scientific verdict is `INCONCLUSIVE_PROTOCOL_DEVIATION_NO_GENERATED_YELLOW`.
- S2 was registered before the strict yellow implementation change. Three
  strict-only 0.5-second trajectories produced exact three-second yellow runs,
  zero direct green transitions, zero collision events, and teleport fractions
  below 1%. Independent review passes. This validates the transition executor,
  not a learned controller.
- S3 ran three one-episode Shared-PPO-LC safety smokes. Yellow and collision gates
  passed, but teleport fractions were 9.6486%-23.1884%. All q_loss values were
  zero because the single episode did not reach learning_start=5000. Independent
  review therefore records a safety-gate failure for an untrained-policy stress
  test, not evidence against trained PPO. Three config changes were final-newline
  serialization only; source content and result telemetry match.
- S4 was preregistered before implementation and evaluated frozen H16 epoch-200
  Shared-PPO-LC checkpoints for seeds 321/322/323 in the repaired strict executor.
  All three pass: 9310 departed vehicles each, zero collisions and direct green
  changes, exact three-second yellow runs, and 2/0/2 unique teleport starts
  (0.0215%/0%/0.0215%). Independent telemetry replay and all 48 source/copy
  checkpoint hashes agree.
- S4 establishes trained-policy safety compatibility only. Old effectiveness
  rankings cannot be pooled with repaired-environment results. The next permitted
  step is preregistration of a matched repaired-environment short retraining
  screen; no 200ep run or algorithm optimality claim is authorized.

## 2026-09-08: Literature-grounded redesign after interrupted H19 prototype

- USER requested a summary of weaknesses and a fresh algorithm/model design,
  informed by transportation journal methods. AI selected H20 BSD-PPO as a
  preimplementation hypothesis, using observed first-crossing latency and
  departure headways to estimate action-specific service under switching and
  downstream-storage constraints.
- Verified publisher records for switching-loss-aware control (TR-C 2022,
  103670), driving-style-conditioned car following (TR-C 2022, 103926),
  position-weighted backpressure (TR-B 2019, 435-461), hybrid adaptive control
  (TR-C 2021, 103154), behavioral/numerical benchmarking (TR-B 2026, 103399),
  plus the ICML 2022 Advanced-XLight paper. Their ideas motivate the design;
  their performance and theoretical guarantees are not inherited.
- H19 remains an unvalidated phase-feature residual prototype. Its earlier
  focused run passed 6/7 tests, followed by an unverified entropy-bound fix.
  Additional static concerns include type reads in traffic-only mode and empty
  phase handling in its cyclic shuffle. No H19 simulation was run. Removed only
  its newly added default agent import, retaining all prototype files/protocols.
- H20 is DESIGN_ONLY: no predictor, collector, run matrix, or new performance
  result exists. The design specifies censored event labels, causal observation,
  traffic-only and shuffled controls, source distinction for oracle vTypes, and
  paired repaired-environment verification. Widths, split seeds, input hashes,
  and numerical entry rules must be frozen before collection.
- New materials: outputs/behavior_signal_summary/dbh_redesign_h20_design_20260908/.
  S5 remains deferred with its original protocol preserved. No route, demand,
  action, reward, simulation profile, or past result was changed.

## 2026-09-08: H20 measured service and independent richer-control gates

- USER authorized autonomous execution and made both final-test queue and delay
  >=10% co-primary acceptance targets. Historical protocols were not rewritten.
  USER subsequently authorized parallel jobs; rich_v2 used two process workers.
  WSL had about18GB available, not the full40GB host RAM; swap remained zero.
- AI implemented read-only connected-lane crossing and right-censored residual
  green-service observations. Measurement pilot321:34541 crossings, three oracle
  types,7200 samples,collision0,direct-green0,yellow3sec,teleports2/9310.
  Frozen S4 final endpoint was reproduced exactly; input/checkpoint hashes matched.
- Independent v1 train601/602/603,test611/612/613,model701/702/703: oracle NLL gain
  1.6513141233% vs simple traffic and1.5475914499% vs stratified shuffled labels,
  both3/3 simulation-seed directions. Six physical gates and independent audit PASS.
- Rich_v2 train621/622/623,test631/632/633,model721/722/723: oracle NLL gain
  1.6320309740% vs rich traffic,1.4126917819% vs shuffled; past motion history
  gain2.3216009824% vs rich traffic. All comparisons3/3 directions and six physical
  gates PASS. All feature scaling used training only; no heldout retuning.
- Thirteen complete frozen-policy simulation trajectories and21 predictor fits
  completed, not13 policy training runs. Thirteen focused unit tests passed.
  Oracle labels are synthetic simulator types; history features are past motion,
  not an externally calibrated driving-style classifier. Neither is a10% control gain.
- Important scope: only residual front-vehicle service during sustained green;
  startup loss and action counterfactuals remain untested. Phase censoring is
  policy-dependent and most raw landmarks have zero exposure. No PPO screening
  or confirmation is enabled by these prediction gates alone.
- Current delay endpoint is dimensionless speed-loss approximation, not seconds
  per vehicle. Final metric contract recorded without changing the endpoint.

## 2026-09-09 startup-readiness audit

- AI audited all six rich_v2 raw landmark files and step telemetry. No explicit
  onset interval, pre-onset feature timestamp, executed action identity or initial
  queue flag exists in the landmark schema. All landmarks are10-second-grid
  observations. This confirms a measurement-scope gap, not a failed H20 predictor.
- Do not fit a startup model from these residual-service records. New prospective
  onset-triggered collection is required, with explicit identities and censoring.
  Wrote startup collection contract; no simulator/algorithm inputs were modified.

## 2026-09-09 startup tracker implementation

- Six unit tests cover initial-green exclusion, empty-lane handling, pre-onset
  feature immutability, interval onset/crossing bounds, phase interruption,
  physical-event precedence and trajectory-end censoring.
- SUMO adapter is implemented and compiles; simulation compatibility remains
  unverified. This is measurement implementation progress, not efficacy evidence.

## 2026-09-09 startup full-horizon measurement PASS

- Frozen S4 seed321 epoch200 policy,7200 half-second steps,unique startup output.
  Collected9302 startup records:8229 original-front crossings,513 empty onsets,
  415 phase censors,78 horizon censors,65 lane-change censors,2 end censors.
  Nonempty onsets included7374 queued and1415 unqueued fronts.
- Label linkage, pre-onset timestamp, actual action identity and empty/censored
  label checks PASS. Safety gate and input hashes PASS; final endpoint exactly
  matches prior S4, supporting read-only noninterference in this pilot.
- This measurement pilot is not heldout predictive evidence. Independent new
  startup splits and interval likelihood must be frozen before model fitting.

## 2026-09-09 startup interval likelihood

- Implemented stable lognormal interval-mass/right-survival loss with5 passing
  analytic/numerical tests, including zero exposure and finite tail gradients.
- Defined independent startup predictive protocol,15-input matched MLP controls,
  new simulation/model seeds and heldout entry criteria. Execution hashes/launcher
  remain pending; no new predictive result exists. Added derived collector for
  past deceleration fraction without modifying frozen startup-smoke source.

## 2026-09-09 startup predictive batch: resolution-limited

- Completed all six registered simulations and twelve matched model fits.
  Arithmetic and frozen-hash independent audit PASS; all six safety checks PASS.
- Original oracle vs traffic NLL gain -4.158756%, oracle vs shuffle -0.260640%,
  history vs traffic -10.928314%; both frozen gates failed. These are prediction
  loss ratios, not traffic-control improvements.
- Post-batch resolution audit found all 44,566 selected events have latency
  intervals [0,1] or [0,0.5], with no positive-exposure censors. Concentrating
  predicted latency near zero can trivially minimize the objective. Interpretation
  is INCONCLUSIVE_INTERVAL_RESOLUTION, not a conclusive behavioral-module failure.
- Original results remain intact. No policy training authorized. Registered a
  bounded exact-onset instrumentation probe before any further predictive fit.

## 2026-09-09 exact-onset implementation

- Added an isolated applied-green hook at World.step_sim entry, after phase
  execution but before simulation advance. Pre-action features remain copied.
- Five new tests plus six original tracker tests pass. Exact timestamps produce
  positive lower bounds in a constructed crossing case. This does not establish
  the empirical distribution or simulator noninterference; replay remains pending.

## 2026-09-09 exact-onset full-horizon probe PASS

- Unique exact_onset_probe_v1 seed321 replay completed in184.947 seconds.
  Safety, label linkage, frozen hashes and identical final endpoint checks PASS.
- Collected9302 records;7374 queued crossing events,7315 with positive lower
  latency bounds. Exact applied-signal timestamps remove the all-zero-lower-bound
  degeneracy found in predictive_v1 without changing simulator step or controls.
- This reused-seed measurement check is not independent predictive validation.
  Next independently review instrumentation, then freeze new predictive splits.
  Original failed/inconclusive batch remains preserved; no policy update executed.

## 2026-09-09 independent exact-onset audit and target refinement

- Independent raw-label/hash/endpoint audit PASS. However7315/7374 queued
  crossings occupy[0.5,1.0] seconds and59 occupy[0,0.5]. Exact measurement
  removes degeneracy but reveals very limited first-front target variation.
- Defer the proposed six-trajectory startup fitting batch: this pilot does not
  justify that expense yet. This is a resource/design decision, not proof that
  startup behavior has no information or that a classifier cannot predict it.
- Next falsifiable target: behavior/history predicts multi-vehicle discharge
  under an executed green beyond traffic state and shuffled behavior. First
  register measurement of original queued vehicles, crossing counts, phase
  censoring and downstream constraints; do not infer counterfactual actions
  from observations collected only under one frozen policy.

## 2026-09-09 multi-vehicle measurement contract and bookkeeping

- Registered10s original-queued-cohort measurement before implementation.
  Counts exclude later arrivals; individual lane changes/disappearance/physical
  events remain explicit censoring. Partial exposure is not a10s service label.
- Nine bookkeeping tests pass, including rejecting observation gaps and falsely
  extended exposure at close. Exact-onset/original tests also pass (20 total).
- SUMO adapter and replay pending. No new empirical prediction/control evidence.

## 2026-09-09 discharge measurement replay

- Registered unique measurement_v1 replay completed in193.201seconds. Safety,
  unchanged source hashes and original traffic endpoint checks PASS.9302 cohorts,
  3804 eligible nontrivial cohorts; original sizes range0..12, eligible counts2..5.
- Raw count variation meets the registered measurement gate but may simply
  reflect initial cohort size. Audit conditional variation and selection induced
  by phase/vehicle censoring before any predictive fitting. Do not equate this
  measurement gate with behavioral information or action-value evidence.

## 2026-09-09 conditional discharge audit

-4530 multi-vehicle cohorts,3804 eligible,106 with discharge deficit. Conditional
  count variation exists at larger sizes; size2/3 counts equal initial size.
- Only126/612 size4 cohorts are eligible; phase censoring strongly selects which
  longer queues receive complete labels. No causal/predictive benefit inferred.
- Completion times vary within size (size2:3.5..4.5s;size3:5.5..7s). Registered
  a duration follow-up contract retaining censored cohorts. Earliest individual
  censor timestamps need an availability audit before conversion or recollection.

## 2026-09-09 duration conversion availability

- Frozen collector resolves all remaining identities together on phase censoring,
  with observed_until set to interval start. In this pilot all individual censors
  are phase censors, so earliest censor time is recoverable without imputation.
-4530 multi-vehicle labels:3698 completed,725 phase-censored,106 horizon-censored,
  1 trajectory-end. All convertible;4772 empty/single cohorts excluded by contract.
- Conservative converter rejects unknown/mixed individual-censor timing rather
  than assigning endpoint exposure. Five focused tests PASS. Pilot not fitted;
  next freeze independent duration prediction protocol with censor caveats.

## 2026-09-09 independent duration prediction protocol

- Registered fresh simulation681..683/691..693 and model781..783 splits;
  common17-feature rich traffic/availability controls plus3 additional slots.
- Matched architecture and budget, train-only normalization, within-size/context
  shuffled behavior and explicit censored likelihood gates frozen before execution.
- Protocol alone is not a launched experiment; launcher and feature tests pending.

## 2026-09-09 duration features implemented

- Frozen17 common features plus3 oracle/history slots implemented. Four tests
  PASS: schema, absent history, future-history rejection and outcome independence.
- No collection or fitting. Source history availability remains partial and is
  explicitly represented in common baseline features rather than hidden.

## 2026-09-09 discharge prediction completed

- Six new trajectories and12fits completed. Oracle NLL gain vs traffic28.99984%,
  vs shuffled28.64256%; history vs traffic5.49184%; all3heldout seeds positive.
  Runtime gates both PASS, six safety gates PASS, frozen hashes unchanged.
- Predictive losses are not control improvements. Synthetic oracle is not
  calibrated behavior; independent audit remains pending. No policy training.

## 2026-09-09 discharge independent arithmetic and raw-label audit

-36 heldout scores have complete model/simulation/variant combinations. Gains
  and pass thresholds independently recalculated, all frozen hashes verified.
- Raw original-identity partitions and connected crossing links verified across
  all6trajectories; multi-cohort counts match4517/4488/4599/4454/4482/4543.
- Audit PASS is limited to arithmetic, source and label linkage. Saved model
  predictions still require inference replay; no control effectiveness inferred.

## 2026-09-09 checkpoint inference replay PASS

- Reconstructed all3heldout datasets, including frozen stratified shuffle, and
  loaded all12saved models and scalers.36scores match exactly (max error0.0).
- No optimizer or simulation used. Predictive evidence is reproducible within
  the implementation; shared feature/loss functions are not an independent
  mathematical implementation. Next separately register action relevance.

## 2026-09-09 action pairing feasibility

- Inspected world/behavior source has no save/load-state path; strict signal
  transition fields live in Python as well as simulator signal states. A SUMO
  snapshot alone must not be treated as paired controller-state restoration.
- Registered fresh-process identical-action-tape replay gate before interventions.
  Two engineering replays only, no new efficacy seed or policy training authorized.

## 2026-09-09 replay state comparator

- Added read-only vehicle/route/signal/controller/event snapshots and a recursive
  comparator with absolute1e-9 float tolerance, strict identity/type/list checks.
- Seven tests PASS including missing identities, route change and nonfinite data.
  Snapshot integration and two-process replay were initially unverified.

## 2026-09-12 recovered replay completion

- Existing two600s tapes each contain1200steps and have identical SHA256 hashes.
  Registered six source/input hashes and32copied checkpoint hashes match.
  Collision involvements/teleport starts both0 in recorded horizon.
- Pairing engineering gate PASS; H20 completed simulations now30. No policy
  update or queue/delay efficacy gain established. Full dependency hashing was
  incomplete in v1; record the limitation and require it prospectively.
- Registered seed811 three-run single-phase probe before implementation. The
  next question is physical action relevance, not another predictive NLL fit.

## 2026-09-12 single-phase probe result

- Three600s runs completed; full identical replay and intervention prefix PASS.
  Only designated phase requests changed and actual signal states responded.
  Recorded collision/teleport counts0. No policy training.
- Control queue integral2347.5 versus intervention2415.0 vehicle-seconds in
  the declared local window: unfavorable prescribed action, not model evaluation.
- Gate NOT PASSED: legacy logger rewrites config seed811 to42 from world
  settings, while unchanged SUMO XML specifies811. Preserve failure and all files.
  Runtime strict-yellow settings verified; full executed-duration audit outstanding.
- Next fix prospective metadata resolution and audit transitions, then bounded
  multi-intersection action-value collection. No10percent control gain established.

## 2026-09-13 configuration recovery verified

- Opt-in frozen simulator guard preserves bytes, rejects resolved seed/runtime/
  route conflicts, and preserves the legacy return dictionary. Five tests pass.
- Recovery v2 failed before simulation because the initial adapter omitted extra
  settings; corrected return contract in registered v3, retained all v2 logs.
- v3 three600s replays PASS hashes/prefix/action/physical-event checks. Actual
  yellow audit:705+705+707 complete segments, every duration3s, no censored segment.
  Cost results reproduce v1, including the unfavorable prescribed intervention.
- Registered18run multi-location probe before implementation; no training yet.

## 2026-09-13 multi-location action probe

- All18runs completed at2workers; all three exact controls, intervention prefixes,
  request boundaries, executed yellow and input-hash checks passed.
- One safety failure: seed821 rank5 vehicle13.30 starting teleport at578s;
  no recorded collision in the batch. Eleven of12pairs passed; batch gate false.
- Raw signed local-window network costs retained for all12pairs, including unsafe
  pair. They are action diagnostics, not final-test controller improvements.
- No training authorized by this failed gate. Next inspect the saved vehicle
  trajectory and simulator log without rerunning or weakening the safety rule.

## 2026-09-13 teleport trace evidence

- Offline trace audit: intervention vehicle13.30 stays on -E28_2 from254s until
  teleport578s, maximum continuous speed<0.1 interval300s. Control enters J20 at
  304s and has maximum continuous stop25.5s. Route edge lists remain the same.
- Log search found no saved teleport reason/warning. Long stagnation is observed;
  red starvation versus downstream blocking remains unresolved. Do not infer a
  SUMO reason code or dismiss the failed safety gate. No new simulations.

## 2026-09-13 movement-service audit

- Net XML maps -E28_2 -> E29_2 to J20/linkIndex5, left turn. Recorded intervention
  signal is red for all277.5sampled seconds from300.5 through577.5. Control has
  7s green and3s yellow in the same sampled window; vehicle crosses at304s.
- Downstream samples include an empty E29_2 at330/360/390s while vehicle remains
  stopped at467.629m. Service starvation is directly observed; the SUMO internal
  teleport reason remains unlogged. Do not claim exhaustive causal isolation.
- Fixed future action tapes cannot react to intervention-induced queues. These
  experiments measure open-loop continuation, not frozen-policy closed-loop value.
  Failed batch remains failed. Next separately register feedback continuation,
  with unchanged safety gates and held-out efficacy testing still required.

## 2026-09-13 feedback diagnostic contract

- Source verifies PPOAgent test=True uses argmax; trainer test calls test=True.
  Closed-loop continuation need not introduce a new policy sampling distribution.
- Registered six600s paired feedback diagnostics, seeds821-823, fixed rank5 at
  300-310s. These reused seeds are not fresh efficacy tests. Whole-network feedback
  resumes after310s; no corrective forced phase, reward change or policy update.

## 2026-09-13 closed-loop diagnostic completion

- Six600s simulations, three paired reused diagnostic seeds, all prefix/request/
  yellow/hash/physical-event gates pass. No collision/teleport recorded.
- Following310s network action vectors differ on460/500/480halfsteps; these are
  repeated held actions, not independent decision counts. Feedback responds.
- Queue-integral intervention minus control over300-600s: seed821 -474.5,
  822 +390.0,823 -356.5 vehicle-seconds. Over300-360s: +16.5,-81.5,+42.0.
  Window-dependent signs prohibit a simplistic short-window effectiveness claim.
- Closed-loop safety result does not retroactively pass open-loop safety or
  demonstrate behavior-module value. Next pre-action action-conditioned modeling
  with separate train/validation states; policy updates remain0.

## Action-value schema registration

- Registered pre-action phase traffic/current-action/candidate-action inputs and
  history statistics, matched common missingness controls, no oracle vTypes.
- Four tests reject future/nonfinite inputs and invalid actions; matched33dim
  layout. No data collection or model fits yet. Seed830 collector smoke required.
- Train831-833/test841-843 pilot has only12states each, explicitly insufficient
  as final evidence. Deterministic ridge fits are not three independent models.

## Seed830 features and prospective action interaction correction

- Two600s feedback branches complete; prefix/actions/yellow/hash/safety PASS.
  Independent pre-action feature equality, timestamp and rebuild checks PASS.
  Simulated acceleration history is not calibrated external observed coverage.
- Ordinary additive linear ridge cannot test state-dependent phase ranking:
  shared state terms cancel in Q(s,a)-Q(s,b). Identified before pilot data/fits.
  Retained v1; registered v2 action-specific120dim blocks with matched schema.
  Seven tests PASS including a constructed preference reversal and future rejection.
- No predictive or control improvement inferred from this structural unit test.
  H20 completed simulations62; new policy training remains0. Full78-run collector
  not launched; four-location/all-alternative orchestration still needs validation.

## Four-location exhaustive collector integration

- Implemented13-mode plan (shared capture plus3 nonbaseline actions at each of
  ranks0/5/10/15), pre-action records for all four locations and per-branch
  prefix/feature/hash/checkpoint/yellow/event audits. No policy core edits.
- Existing offset1 runner semantics retained; parser now accepts registered
  offset1/2/3. Exhaustiveness/window tests plus old configuration/yellow tests:
  17PASS. These unit tests do not establish simulation success.
- Seed834 engineering batch launched separately from train/holdout seeds.
  Pilot78-run collection remains unlaunched until engineering gate passes.

## Seed834 completion, pending executed-phase review

- All13 branches completed with existing length/safety/yellow/prefix/features/
  requested-action/hash/checkpoint gates PASS. No Python processes remain.
- Several alternative branches have identical aggregate outcomes, including all
  three rank15 alternatives. Equality alone proves neither a bug nor equivalent
  executed actions. Audit raw signal trajectories and action-to-phase mapping
  before treating these labels as exhaustive effective action comparisons.
- No learned control benefits established. H20 simulations75; new policy updates0.

## Executed-action audit and pilot launch

- Raw seed834 signal trajectories confirm12/12 alternatives attain the intended
  green throughout303-310s. All12within-location pairs have distinct lamp states.
  Six pairs nevertheless have identical full vehicle trajectories. Thus equality
  is not an unexecuted-command artifact; do not invent a causal explanation.
- Added executed-green gate to prospective collector without changing simulation.
  All17existing tests pass. Train831-833/holdout841-843 pilot launched,78planned
  runs,2workers, fixed frozen-policy continuation. No pilot results/fits yet.

## Action-value pilot negative result

-78/78 completed; all registered collector gates passed. No live Python process.
- Frozen alpha1 ridge: traffic heldout MAE1.892894, history1.796698 (5.08199%
  reduction). History regret improves onlyseed843, not841/842; DO_NOT_PROMOTE.
  Regret traffic/history:841 .92625/.92625;842 1.281667/1.281667;
  843 .4975/.474583. These are counterfactual queue-count regret, not paperdelay.
- Matrix ranks48/48 with only12training states. Predictive accuracy is not
  sufficient evidence for action selection or control gains. No policy updates.
- Training baseline delta targets0 but nonzero fitted baseline MAE motivates
  one prospective anchored-contrast training-only CV diagnostic. It may fail;
  no causal attribution and no reselection on inspected holdout841-843.

## Anchored contrast stopped

- Registered training-only6fit CV completed. Baseline zero identity holds;3tests
  pass. History MAE1.720439469 vs traffic1.675369645;regret improves1/3folds.
-831 history regret2.3725 vs1.919166667 breaches5%gate;832ties;833improves.
  STOP_ANCHORED_CANDIDATE. Anchoring does not rescue the tested behavioral model.
- Both current linear action-value candidates fail promotion. No policy updates,
  no new simulations, no10%claim. Next bounded evidence review of phase-specific
  inputs and sample identifiability, not another hyperparameter sweep.

## Training design review

- Training-only audit:12states,48rows,120columns,rank48/nullity72 for both
  designs. Ridge uniqueness is unaffected; unregularized parameters underidentified.
- Behavior summaries are nonconstant but pooled across phases; availability1 and
  span10s everywhere. No evidence about sparse real-world behavior coverage.
- These are limitations, not proven failure causes. Next audit offline phase
  membership reconstruction before registering any replacement model or collecting
  more data. No new fits or simulations this round.

## Phase membership reconstruction feasibility

- Training831-833 only:12/12states history IDs join to pre-action300s lane
  snapshots.45/48phase counts reproduce stored phase traffic counts,0mismatches.
- Three phases were never observed before300s in the respective trajectories;
  no guessed mapping. Audit INCOMPLETE pending static/cross-training-seed mapping.
- This reconstruction assigns historical acceleration to current lane membership,
  not historical lanes or identified driving styles. No newmodel/fit/simulation.

## Static phase completion

- Cross-training-seed map alone leaves3state-phase entries unobserved(v2).
- Single static program contains4unique green states;3already observed states
  match. Unique remaining state resolves missing ID without an order assumption.
- v3reconstruction48/48countmatches,12/12samplejoins,0unresolved. Originalv1/v2
  retained. This establishes current-membership feasibility only, not efficacy.

## Compact phase-relative schema

- Registered one7column phasecontrast candidate,6training-only CV fits maximum.
  No actiononehot; explicit baselinezero; matched availability/samplecount.
- Two schema testsPASS, no fit yet. Failed candidates remain stopped; no10%claim.

## Phase-relative candidate stopped; bounded family closed

- Six phase-relative CVfits executed: historyMAE.897024402 vs traffic.956934049,
 6.26058%prediction improvement; regret improvement only1/3folds. Gatefails.
-5unit testsPASS;6independent arithmetic checksPASS. No new simulation/policyupdate.
- All3registered action-value candidates now exhausted; no10%control result.
  Branch closure report distinguishes this family from all conceivable methods.
  Pause autonomous iteration rather than an unregistered sequence of variants.

## H21 redesign following user correction, 2026-09-14

- User explicitly requests a different algorithm, not another H20 linear variant.
- New proposed BS-NPC separates learned movement service from network-constrained
  joint phase planning. PPO is a comparator, not the proposed controller backbone.
- Five synthetic engineering tests pass: recurrent update, conservation/shared
  storage, blocked/red demand, joint search, invalid inputs. These are not SUMO
  evidence. Occupancy is not queue; exact reward replay and queue/speed prediction
  remain required before deployment. No control improvement has been established.
- H20 remains closed with all negative evidence preserved; its heldout seeds must
  not become the tuning set for H21. Formal queue and approximate delay must both
  meet the independent 10-percent acceptance threshold.

## H21 metric and label contracts

- Base reward adapter matches 128 seed903 fixtures evaluated by real production
  metric/reward methods. Queue uses road-weighted means, not all-lane weighting.
- Censored service observations are explicitly missing, never substituted zero.
  Causal feature timestamps are enforced. Nine combined engineering tests pass.
- Live collection, bonus/scaling replay and full controller remain pending. These
  tests provide no evidence of queue or approximate-delay improvement.

## H21 live trace, seeds904/905

- Two600s SUMO capture runs pass trace gate across all16intersections, no collision
  or teleport; frozen inputs unchanged.7387confirmed crossings observed.
-38368base scheme_a reward comparisons have max absolute error0.
-11383lane-change/unknown transitions retained, not discharge labels. Saturation
  eligibility, agent bonus/scaling and predicted-state rollout remain unaudited.
- No fitted controller or control improvement. Next audit must resolve usable
  movement-level service labels rather than equating trace success to efficacy.

## H21 transition audit: bounded scope failure

- All7387crossings reconcile;11383unknown events are same-edge lane changes;
  no unresolved transition remains. Two classifier tests pass.
- V1 gate fails initial_scope for both seeds: no0s snapshot and0.5s already has
  vehicles. Preserve failure; exclude initial interval in a separately frozen
  dataset rather than reconstructing unobserved state or repeating whole batch.
-2518crossings lack both-endpoints-green exposure; not saturated capacity labels
  and not automatically safety violations. Model realized discharge conditional
  on traffic/action/history instead of unobserved latent service capacity.

## H21 recurrent realized-discharge predictor failed

- Fresh scoped dataset excludes missing start interval;100224rows per engineering
  seed904/905,192movements. This is not100224independent experimental replicates.
- Two equal-budget5epoch fits: current MAE.0671466,NLL.1236458,positiveMAE.8744920;
  history MAE.0684668,NLL.1410124,positiveMAE.9502292. History fails advancement.
-11independent saved-prediction checks PASS. No refit on905 and no controller gain.
- Next one bounded current-state bypass plus history-residual hypothesis requires
  new protocol/trajectories; do not infer all behavior modules are ineffective.

## B22 baseline selection readiness

- User redirects research to strongest existing baseline before adding a module.
- Eight configurations smoke-tested at seed1101; five learning methods have real
  optimizer updates but fail zero-teleport gate. No efficacy ranking is justified.
- SOTL checkpoint-interface failure repaired in an isolated adapter; recovery PASS.
- Critical comparability issue: rules sum lane delay, learned models average it.
  Common read-only evaluator has five passing tests; live integration pending.
- See experiments/b22-baseline-selection/smoke_audit.md. No baseline champion yet.

## B22 common evaluation and formal screen start

- Agent-independent live metrics passed8/8 configurations at60 final-test decision
  samples and960 intersection samples each. Queue matched native exactly. For five
  learned configurations, native/common delay differed by at most1.65e-8.
- Rule-controller native delay was about12times the common value in this network,
  confirming that historical native delay cannot rank rules against learned methods.
- Smoke teleport events were mostly in final test (DQN41/41, PressLight41/45,
  PPO52/53, PPO-LC45/48, shared PPO-LC33/33); one episode is not efficacy evidence.
- FRAP/MPLight deferred because their existing configs assume eight phase pairs while
  repaired Changsha exposes four actions. SAC lacks a reproducible config and uses a
  separately scaled reward. Deferred is not rejected.
- Matched-budget screen now has24 frozen tasks: eight configurations x seeds1111-1113.
  No strongest baseline until screen analysis and independent200ep confirmation.
- User-authorized parallelism amendment adds exactly one audited sidecar for the
  final queued Shared-PPO-LC seed1113 task. Actual concurrency is3; measured after
  launch:16.9GB WSL memory available, swap0, GPU1.75/16.30GB. No fourth worker.
- A second user-authorized amendment adds three tail-task sidecars: Shared-PPO-LC
  seeds1111/1112 and PPO-LC seed1113. Six children verified. Post-launch resources:
  WSL available12.7GB,swap0,GPU2.76/16.30GB. Six is the hard operational ceiling.
- A third user-authorized amendment adds three more tail-task sidecars: PPO-LC
  seeds1111/1112 and PPO seed1113. Nine distinct children were verified with
  COMPLETED9/RUNNING9/PENDING6/FAILED0. Post-launch resources were WSL available
  7.2GB, swap0, and GPU3.84/16.30GB. Nine is now the hard operational ceiling;
  no tenth worker is authorized. This execution change does not alter the frozen
  scientific protocol or provide early ranking evidence.

## H21 residual candidate stopped after fresh trajectory evaluation

- Three fresh600s captures907/908/909pass safety/hash/trace checks. Two residual
  tests PASS. Two5epoch fits on907/908, evaluation909only once.
- Current MAE.05745389,NLL.11349946,positiveMAE.85033494;history.05746971,
  .11351095,.85052347. No2%gain, no positive-error benefit;DO_NOT_PROMOTE.
-11independent arithmetic checks PASS. No control update or control benefit.
- Stop encoder changes without new information evidence. Next training-only
  headway/startup-event availability audit on907/908, not tuning against905/909.

## B22 screen result, safety attribution, and independent confirmation

- The frozen 24-run matched-budget screen completed without engineering failures.
  Shared-PPO-LC was the efficacy lead relative to PPO: mean queue improved
  20.5479% and the dimensionless speed-loss delay proxy improved 8.8525%; travel
  time and throughput also improved. Queue improved in 3/3 paired seeds and delay
  improved in 3/3, but final-test teleport starts were 7, 3, and 4. Therefore no
  learned method passed the preregistered zero-teleport gate and no strongest
  baseline was confirmed by the screen.
- The offline safety audit reconciled event-start and unique-vehicle counts for all
  24 runs. A first parser comparison incorrectly mixed event starts with unique
  vehicles; that engineering failure is retained and the corrected audit reports
  2032 event starts in total. Shared-PPO-LC had 14 starts across its three tests,
  versus 95 for PPO, while FixedTime had zero. Explicit reason text was unavailable
  in the original no-warning logs.
- A checkpoint-only diagnostic replay reproduced 12 final tests without training
  and matched checkpoint hashes, action-sequence hashes, and all common metrics.
  It parsed 125/125 SUMO warnings. Every warning was a yield timeout, every mapped
  connection was a left turn, and every warning lane used index 2. This supports a
  reproducible association between the learned control sequence and left-turn yield
  timeouts; it does not prove universal causation or waive the frozen safety gate.
- A fresh six-run 200-episode confirmation is now running for PPO and Shared-PPO-LC
  on untouched seeds 1121-1123, with three workers. Promotion requires all Shared
  seeds to pass engineering checks and have zero final-test teleports, lower mean
  queue and delay than PPO, paired improvement on both metrics in at least 2/3
  seeds, and bounded travel-time/throughput costs. The 10% target remains an
  acceptance benchmark, not an optimized or guaranteed output.
- The first confirmation controller disappeared without traceback after PPO seed
  1122 completed and while two PPO runs and one just-started Shared run were active.
  This is an infrastructure interruption, not a completed method result. All partial
  artifacts were archived; PPO seed1122 remains immutable, and only incomplete or
  never-started runs entered the original hash-validated resume path.
- The recovered independent confirmation completed 6/6 with all engineering and
  integrity checks passing. Shared-PPO-LC did not reproduce its screen advantage:
  mean queue was 0.3301% worse and dimensionless delay 0.3470% worse than PPO.
  It won queue on 1/3 paired seeds and delay on 1/3. Only 1/3 Shared seeds had zero
  final-test teleports. Travel time and throughput were essentially neutral and
  slightly favorable, but these guardrails cannot rescue failed efficacy and safety
  gates. Shared-PPO-LC is not confirmed as the strongest eligible baseline and the
  dual 10% target is not met. The bounded Shared rescue branch is closed without
  seed replacement or retuning.

## B23 expanded strong-baseline audit and linked screen

- FRAP and MPLight remain deferred because their available configurations hard-code
  eight phase pairs while the repaired Changsha network exposes four signal actions.
  CoLight remains deferred because the active environment lacks its graph extension
  dependencies. Copying phase mappings or changing the environment solely to make
  these methods run would invalidate the matched comparison.
- Initial one-episode smoke artifacts showed that MAPPO, MA2C and MADDPG could load
  the network, emit 16-by-4 actions and update parameters. A saved-artifact audit
  corrected a checker that had looked for travel time and throughput in the common
  metric block instead of the native metric block; no run was repeated or changed.
- A subsequent ten-episode safety diagnostic is configuration-invalid for intended
  multi-agent ranking. Unique aliases in `model.name` bypassed the trainer's native
  `link_agents()` path, and MADDPG performed zero optimizer updates under its
  inherited interval. The runs are retained as negative configuration evidence and
  are excluded from efficacy claims. PPO also failed the short-budget safety
  calibrator, so the diagnostic cannot characterize mature-policy safety.
- Corrected linked smoke v2 preserved unique output aliases but restored native
  model names. MAPPO, MA2C and MADDPG each linked all 16 agents, changed parameters,
  completed 2400 world steps and passed interface/hash checks. Smoke metrics and
  teleport counts remain descriptive only.
- A fresh paired 50-episode screen is running for PPO, MAPPO, MA2C and MADDPG on
  seeds 1211-1213. It uses 7200 world steps per episode (3600 simulation seconds),
  six workers, fixed OD/departures/routes, unchanged actions and reward, and common
  read-only queue plus dimensionless delay. No behavior module is active. Promotion
  requires both primary metrics, paired-seed consistency, bounded travel-time and
  throughput costs, and safety no worse than PPO; no winner is forced.
- The B23 screen completed 12/12 with no failed run, harmful log hit or residual
  process. PPO was the only queue-delay Pareto method. Its means were queue
  12.584549 and dimensionless delay 0.338888. MAPPO degraded queue by 145.516%
  and delay by 16.977%; MA2C degraded them by 563.994% and 48.659%; MADDPG by
  563.077% and 48.168%. Each alternative lost both paired metrics in 0/3 seeds
  and also had larger travel-time, throughput and teleport costs.
- No B23 method advances to 200-episode confirmation. PPO is retained only as the
  strongest reproduced comparator in this audited candidate set, not as a global
  optimum. The next bounded candidate must be a minimal behavior module on PPO;
  adding another multi-agent architecture is not supported by these results.

## B24 minimal phase-aligned behavior residual

- B24 keeps the local PPO actor, behavior-independent critic, PPO objective,
  reward, action space, OD, departure times and route paths unchanged. A shared
  width-16 phase-wise MLP reads current Calm/Neutral/Aggressive vType counts and
  adds one zero-initialized residual to each phase logit. It is an oracle
  controlled upper-bound because simulation vTypes are read directly; it is not a
  deployment claim about an external behavior classifier.
- Unit checks verify exact PPO equivalence at initialization, critic independence
  from behavior and gradient flow into the residual head. The paired smoke passed:
  both methods made 128 optimizer steps; all 16 candidate agents observed all
  three vType labels, produced action-varying features and nonzero learned
  residuals, with zero reconciliation failures or unknown types. Identical smoke
  metrics are expected from zero initialization and are not efficacy evidence.
- A hash-registered paired 50-episode screen is running on untouched seeds
  1231-1233: PPO versus PBR-PPO, six workers, 7200 world steps per episode and
  final test. Advancement is conditional on lower mean queue and dimensionless
  delay, at least 2/3 paired wins on both, bounded travel-time/throughput costs,
  safety no worse than PPO and valid behavior mechanism diagnostics. The dual 10%
  target is reported but not optimized or guaranteed.
- The screen completed 6/6 with integrity and mechanism checks passing, but the
  candidate failed efficacy and guardrails. Relative to PPO, mean queue changed
  from 12.36956 to 14.25729 (-15.2611% improvement, i.e. degradation), and the
  dimensionless delay proxy changed from 0.338978 to 0.342246 (-0.9641%). It won
  queue in 2/3 paired seeds but delay in only 1/3; seed1233 queue degraded 44.79%.
  Throughput fell 2.7038%, and final-test teleport starts increased from 106 to
  159. Travel time cost was 0.5972%.
- `STOP_B24_CANDIDATE`: no 200-episode confirmation is authorized. The behavior
  channel was correctly read and learned nonzero residuals, so this result rejects
  the present direct actor-logit residual, not the data pipeline. Before another
  training candidate, the outer loop must establish a more specific link between
  behavior information and action value; another blind actor fusion is not justified.

## B25 phase-vType action-value audit

- A preregistered, zero-simulation audit reused the 96 H20 counterfactual outcomes.
  The traffic-only ridge model and an equal-dimensional candidate differed only by
  exact action-aligned Calm/Neutral/Aggressive counts and phase presence. Training
  used simulator seeds 831-833; seeds 841-843 were reused as an explicitly touched,
  exploratory evaluation set and cannot authorize PPO training.
- Integrity passed: all 96 phase counts reconciled exactly to captured vehicles,
  all predictions were finite, and no route, reward, action, simulator or policy
  update was performed. Phase-vType features reduced held-out MAE from 1.892894 to
  1.827054, a 3.4783% relative improvement.
- The predictive gain did not alter control ranking. Traffic-only and phase-vType
  models selected the same action in all 12 held-out intersection decisions and
  had identical mean action regret on every evaluation seed (841: 0.92625; 842:
  1.281667; 843: 0.49750). The required regret improvement on at least 2/3 seeds
  therefore failed.
- Decision `STOP_PHASE_VTYPE_ACTION_VALUE_BRANCH`: aggregate phase composition is
  not sufficient action-value evidence. No fresh counterfactual validation and no
  PPO training are authorized. A next bounded audit may test only a more mechanistic
  hypothesis: whether the behavior of queued leaders near the stop line predicts
  phase-specific startup/service potential beyond the same traffic state.

## B26 head-of-queue behavior service-value audit

- B26 froze a more local representation before execution: at most the three slow
  vehicles nearest the stop line on each lane served by a candidate phase, limited
  to 80 m and 2 m/s. Features encode lane-leader types, near-queue type shares and
  a transparent service index derived from the controlled synthetic accel/tau
  profiles. No simulation or policy update was performed.
- All 96 rows passed source and membership checks. Forty-one action rows contained
  a nonempty near-queue service set. The candidate reduced held-out MAE from
  1.892894 to 1.712731, a 9.5179% relative improvement, and changed one of twelve
  exploratory held-out action choices.
- That single change eliminated regret at seed842/rank10, reducing seed842 mean
  regret from 1.281667 to 1.136667. Actions and regret were unchanged on seeds841
  and843, so the registered requirement of lower regret on at least 2/3 seeds
  failed despite the stronger predictive result.
- Decision `STOP_HEAD_QUEUE_SERVICE_VALUE_BRANCH`: no fresh validation or PPO
  training is authorized. One final preregistered diagnostic may test incrementality
  above H20's observed acceleration history. Regardless of its result, the touched
  841-843 set must then be retired from feature proposal and tuning.

## B27 final incremental audit and pivot

- B27 gave both models the identical causal ten-second acceleration summary and
  tested only the incremental B26 head-of-queue service features. Six focused tests
  passed, all 96 outcomes were preserved, source hashes matched, and an independent
  CSV calculation reproduced every MAE and per-seed regret.
- Incremental service features reduced held-out MAE from 1.796698 to 1.581812
  (11.9600%), confirming predictive information. This still did not become stable
  action value: regret improved only on seed842, worsened on seeds841 and843, and
  seed841 violated the registered 5% degradation guardrail.
- Decision `RETIRE_H20_FEATURE_PROPOSAL_DATASET_AND_PIVOT`. Seeds841-843 are retired
  from proposal, tuning and model selection. No policy training is authorized.
  Across B25-B27, prediction accuracy repeatedly improved while action ranking did
  not, so lower prediction loss must not be presented as control benefit.
- B28 is frozen as a causal-scale pivot: fresh seeds, all 16 intersections, fixed
  behavior-adjusted service-pressure prior on unchanged PPO logits, and paired 60 s
  network counterfactuals. It is not another fit on the retired twelve states.
  Implementation is held until account weekly capacity resets because remaining
  capacity was approximately 10%, below the user's 15% launch threshold.

## B28 static checkpoint and repaired-S4 compatibility audit

- The preregistered read-only audit passed before any B28 implementation or
  simulation. All 15 critical B22 registered hashes still match, including the PPO
  implementation, SUMO world, trainer, common metrics, three PPO configs, three
  simulator configs, three runtime SUMO configs, road network and fixed route.
- All 48 final epoch-200 PPO files are present and strictly load into the current
  actor/critic classes. Every checkpoint has a 16-feature input, two 128-unit hidden
  layers and four action logits. The repaired S4 network independently parses as 16
  signalized intersections with four controllable green phases each.
- The route-equivalence audit remains PASS: OD, departure times and route edges are
  fixed. The B22 configs retain signal-only control and disable route guidance,
  rerouting, dynamic assignment and behavior reward.
- B22 seed1121 remains a registered warning because its historical final test had
  one teleport and was not safety-eligible. It is not removed or replaced; B28 must
  retain the checkpoint and apply the fresh paired teleport/collision guardrails.
- This is a static compatibility result only. It does not establish control benefit
  or authorize PPO training. The account usage-limit interface is unavailable, so
  weekly remaining capacity cannot be verified above the user's 15% threshold;
  implementation and the 30 paired branch simulations remain on resource hold.

## B28 fresh network-coordinated counterfactual validation

- Implemented the frozen all-16-intersection behavior-service prior outside the PPO
  training code. Eight focused tests passed. A first paired smoke exposed a shared
  audit-interface error after the horizon; both logs and snapshots were preserved,
  the recovery was documented, and no method parameter changed.
- All 30 registered branches then completed, producing 15 matched pairs on fresh
  seeds1311-1313 and decision times600/900/1200/1500/1800 s. Integrity, fixed-route
  boundaries, signal transitions and paired safety guardrails passed. Independent
  arithmetic reproduced every aggregate, and no authoritative run log contained a
  traceback, OOM, kill or TypeError.
- The prior changed at least one of 16 intersection actions in only5/15 pairs. Mean
  stopped count improved0.305558% and dimensionless lane speed-loss delay improved
  0.028798%. Both paired medians were0%, and only seed1312 improved both metrics;
  seeds1311 and1313 did not.
- Decision `FAIL_B28_CLOSE_FIXED_BEHAVIOR_PRIOR_DIRECTION`. The dual10% benchmark
  was not met, no PPO smoke or training is authorized, and seeds1311-1313 are now
  retired from proposal/tuning. The result reinforces the B25-B27 finding that a
  behavior signal can be measurable without becoming useful control action value.

## H21 controlled service-event availability audit and family closure

- Froze the event definitions and gates before implementation. The audit read only
  existing training traces907/908, never read evaluation seed909, and performed no
  simulation, fit or policy update. Four focused tests and an independent28-check
  count/median/hash audit passed.
- Retained2,548 causally eligible events across all16 intersections in each seed.
  Every per-type count gate passed. Pooled queued-discharge headway showed the same
  descriptive ordering on both seeds: Calm3.5s, Neutral3.0s, Aggressive3.0s.
- Evidence was nevertheless inadequate for control promotion. Only6 and9 movement
  strata had three observations for both Calm and Aggressive, below the frozen16.
  Startup lost-time medians were0.5s for every type on both seeds, exposing a hard
  resolution limit in the current0.5s snapshot/crossing representation.
- Decision `FAIL_CLOSE_H21_OBSERVATION_HISTORY_SERVICE_EVENT_FAMILY`. H21 is closed;
  no recurrent fit, planner fit or online controller is authorized. New work first
  requires finer-grained service instrumentation and fresh preregistered evidence,
  not another architecture on the same traces.

## Bounded stop after B28 and H21

- There is currently no behavior-aware control candidate authorized for another
  simulation or PPO training stage. The dual 10% queue/dimensionless-delay control
  benchmark remains unmet, and no tested algorithm is established as optimal.
- This is an evidence stop rather than a resource stop. Available memory and GPU
  capacity do not repair the missing within-movement coverage or 0.5 s startup-time
  resolution. The next defensible research unit is new preregistered measurement,
  not another architecture on the same traces.
- Consolidated decision report:
  `outputs/behavior_signal_summary/bounded_research_stop_20260922.md`.

## H22 high-resolution service measurement

- Reopened only the measurement condition recorded by the bounded stop. H22 used
  a0.1s SUMO tick, the unchanged20s deterministic policy interval, a fixed PPO
  checkpoint and the route-equivalent balanced synthetic profile assignment. No
  model fit, policy update, reward/action change or route-path change occurred.
- The first real smoke failed before any measured tick because phase discovery used
  a fixed500-tick window: at0.1s it observed only two actions. A documented local
  recovery retained the established250s physical discovery horizon. The recovery
  smoke passed. A separate import-path launch failure also occurred before seed
  staging and was preserved; the next immutable output completed normally.
- Mechanism seeds1401/1402 completed18,000 ticks each with zero collisions, no
  direct green transition, under0.05% teleports, matching checkpoints/hashes and no
  harmful log hit. Across9,307 retained events, startup medians were Calm1.0s,
  Neutral0.9s and Aggressive0.8s; headway medians were Calm3.0s, Neutral2.6s and
  Aggressive2.4s on both seeds. Eligible same-movement strata far exceeded the
  frozen minimum and direction shares were95%-100%.
- Independent arithmetic/hash audit reproduced the PASS before seed1403 was read.
  The untouched replication then passed and was independently reproduced on4,686
  events: startup1.0/0.9/0.8s and headway2.9/2.6/2.4s for Calm/Neutral/Aggressive.
- H22 establishes a reproducible controlled-synthetic service mechanism at adequate
  resolution. It does not establish online signal-control benefit, field validity,
  algorithm optimality or the dual10% queue/delay target. It authorizes only a new,
  separately frozen action-relevance test of a simple service-demand control prior.

## H23 required-green-time action relevance

- Froze a deliberately simple, coefficient-free module before execution. It used
  H22 mechanism-seed startup/headway medians to convert every stopped vehicle in
  each served lane into expected required green seconds, then equally fused the
  required-green-time rank with the unchanged PPO logit rank. PPO, reward, action
  space, OD, departures, route edges, and checkpoints were unchanged.
- The first engineering smoke was blocked before any tick by a correct frozen-
  dependency check because copied flow metadata named the old spatial scenario.
  The failure was preserved; metadata-only recovery passed2/2 branches. Two
  analyzer entry-point failures were also preserved and changed no raw result.
- All30 registered formal branches completed on fresh seeds1501-1503, retaining
  all15 matched pairs. Raw-artifact independent audit reproduced every aggregate,
  verified fixed hashes and checkpoints, and passed pair integrity. One candidate
  branch added one teleport start relative to its baseline, so safety did not pass.
- The fusion changed actions in only9/15 pairs, with median one of16 intersections.
  Queue changed from130.561111 to130.679722 (-0.090847% improvement) and current
  dimensionless speed-loss delay from0.2752945 to0.2763034 (-0.366473%). Paired
  medians were0% and no seed improved both outcomes.
- Decision `FAIL_H23_CLOSE_REQUIRED_GREEN_TIME_FUSION`. The replicated physical
  service mechanism did not translate into useful phase-action value through this
  simple strongest-baseline module. No ablation, PPO smoke, training, or optimality
  claim is authorized; the dual10% benchmark remains unmet.

## H24 new literature-driven network predictive control

- User requested a new design beyond the previous algorithms. Reviewed verified
  original 2024-2026 journal/conference sources. hCAFE (AAAI2026) motivates
  configuration-aware finite link storage and joint inflow/outflow; C-MP
  (TRB2025) motivates current platoon/speed-aware pressure. HyLight (TRC2026),
  FuzzyLight (KDD2025), RobustLight (ICML2025), VLMLight (NeurIPS2025) and X-Light
  (IJCAI2024) were assessed but not directly transplanted because their actions,
  sensing assumptions or validation scope differ. Venue status is separately
  documented; G2P-XLight is labelled only as a preprint.
- Registered H24 before simulation: all16 intersections, fixed existing route,
  0.5s ticks,10s actions,3s yellow,30s model horizon, one bounded coordinate sweep.
  Behavior modifies measured service time inside conserved network dynamics;
  native MaxPressure and identical behavior-neutral N-MPC are explicit controls.
  No PPO update, no new reward/action, no route setter or future-demand lookup.
- Original12 unit tests passed. The first smoke exposed a genuine engineering
  mismatch: current stopped queue/full occupancy differ from the original reward
  generator's waiting-history and detected-vehicle vectors. Original smoke is
  retained as failed, not relabelled. A separately registered recovery adds an
  explicit fixed detector/history-offset projection, not an altered reward.
- Original plus recovery tests passed26/26. Repaired two predictive smoke runs
  passed; the valid unchanged native MP smoke was reused after config/hash audit.
  All16 intersections, existing actions, runtime signal-only flags, no optimizer
  steps, reward algebra, relative safety and independent raw-mean arithmetic passed.
  This authorizes only the already frozen exploratory screen on fresh1601-1603.
  No control benefit,10% improvement, global optimality or field validity is yet
  established. Strongest safety-qualified baseline remains unresolved.

## H24 final exploratory result and metric-definition limitation

- All9 fresh screen runs completed,FAILED0,1800s each,seeds1601-1603,all16 nodes.
  Independent standard-library audit passed310/310 checks, including raw180-sample
  means, paired arithmetic, standard deviations, guardrails and frozen hashes.
- Neutral N-MPC vs native MP improved the inherited queue proxy9.4024% and
  dimensionless delay13.2741%, with3/3 paired dual wins. BH-NMPC vs MP improved
  9.1945%/12.8410%, but BH-NMPC vs its matched neutral model worsened both by
  0.2294%/0.4995%, with only1/3 paired dual wins. The registered2% behavior
  promotion gate failed: `FAIL_H24_CLOSE_V1`. Gains vs MP come from the predictive
  backbone, not evidence that the behavior module helps.
- Collision counts0. Teleport starts MP1/4/3,neutral1/0/0,behavior0/0/0. Relative
  safety/throughput/travel guardrails passed. No reward ranking or seed exclusion.
- Source inspection found a documentary measurement bug: the inherited common
  queue reads lane_waiting_count, which includes detected vehicles with positive
  waiting history, not strictly current stopped vehicles. No reward/evaluator
  source was changed. H24 explicitly labels this legacy queue proxy and preserves
  all original arithmetic. Current delay is dimensionless, not seconds/vehicle.
- Consequently no dual10% actual-queue acceptance is certified. Strongest baseline
  is unresolved and fresh formal validation has not run. H24 selection seeds are
  not to be reused for tuning. Neutral N-MPC is an unqualified new candidate for
  a separately registered physical-metric/strong-baseline audit, not a final
  algorithm. No BH v1 training or architecture escalation is authorized.
  The final audit additionally checked raw cumulative safety counters, every
  joint action and per-seed initial-state hashes rather than trusting flags alone.

## H25 new user-authorized prefix-service hypothesis

- H24's behavior penalty does not prove an attachment bug. Code does establish
  that it averages all stopped styles per lane and freezes that average across
  the30s horizon,ignoring changing queue leaders and typed moving arrivals.
  H25 changes only this representation,not the network planner or objective.
- Registered fresh1610 smoke,1611/1612 shadow prediction,and conditional1621-1623
  control screen before implementation/simulation. The candidate consumes ordered
  style cohorts FIFO and propagates that discharged mass using unchanged lane
  turn-share approximations. Current moving arrivals retain their sensed type.
  Perfect synthetic identification is not real-world parameter calibration.
- Twenty-nine combined unit/gate/regression tests and2/2 smoke runs passed.
  All-neutral rollout matches the frozen original;physical stopped counts match
  SUMO halting counts exactly in smoke. Safety/boundaries/reward/routes passed.
  These engineering results establish neither prediction nor control benefit.
- Only the neutral controller acts during the pending fresh prediction gate.
  Prefix and neutral models forecast the same10s action interval. Prediction
  coverage,service MAE and physical-queue MAE gates must pass an independent
  raw-label arithmetic/hash audit before any behavioral control comparison.

## H25 final prediction result

- Two fresh neutral-acting trajectories completed in66.203/66.207s,each1800s,
  all16 nodes. Eligibility963/966 lane-intervals across16 owners each;total1929.
  Initial-nonempty queue samples17759. All engineering/coverage checks passed.
- Prefix service MAE0.748238 vs neutral0.680803:9.9053% worse,not a control-
  metric percentage. Both seeds worsened(-10.6038%/-9.1992% error reductions).
  Physical queue prediction MAE0.557413 vs0.546434 also worsened. Frozen gate
  `FAIL_H25_CLOSE_V1`;no behavioral control screen or training was run.
- Independent raw/hash/eligibility/action arithmetic audit1867/1867 and separate
  post-run crossing-uniqueness/safety audit41/41 PASS. Physical vs halting count
  difference0;neutral-limit maxerror0;stylemass error<1.25e-14. No seed deletion.
- Prediction neutral teleport counts1/0,collision0;candidate shadow predictions
  could not affect those trajectories. All exclusions preserved. Retire1611/1612
  from tuning/selection,leave1621-1623 and1701-1705 untouched. No final10% claim.
- Code-level sequencing was successfully implemented but failed predictive
  adequacy. This does not prove all behavior modules useless or establish one
  causal culprit. A separate effective-service identifiability/calibration
  question and physical-queue/strong-baseline audit are more defensible than
  enlarging the architecture or running this failed version longer.

## H26 preregistered parameter applicability, before correction design

- Human requests validating service parameters in the current traffic model,
  not increasing module complexity. Registered one-pass pooled vs per-style
  medians using calibration1631/1632; fresh holdout1633/1634 is not used for fit.
  H25 heldout1611/1612 and formal reserve1701-1705 are not accessed for this fit.
- Only unchanged neutral N-MPC acts; current0.5s dynamics, all16 intersections,
  OD/departures/routes/vTypes/reward/actions remain fixed. Typed observations
  are controlled synthetic oracle data,not real vehicle-parameter calibration.
- Twenty combined measurement,gate and regression tests PASS. Engineering
  smoke1630 completed300s in18.219wallseconds. Read-only raw signal check found
  291completed yellow periods,all3.0s,no direct green transition,uniform0.5s clock.
  This authorizes bounded data collection only,not a new correction or training.

## H26 completed: parameter signal does not establish model applicability

- Four fresh neutral-acting1800s trajectories complete,FAILED0,all16 nodes.
  One-pass current-calibration pooledheadway3.0s,perstyle3.5/3.0/2.5s;allstartup
  observedlatencies0.5s. Frozen calibration hash before holdout scoring;no refit.
- Heldoutheadway MAE0.421651->0.389774,7.55999% error reduction. Startup unchanged.
  Servedcount MAE0.872399->0.858400,only1.60460%,below frozen5%;bothseeds improve
  1.16804%/2.06185%. Physicalqueue MAE0.575446->0.575062,small aggregate decrease.
  Originalfixedtable countMAE0.743452 is lower than bothfits;not selected posthoc.
  Gate`FAIL_H26_PARAMETER_TRANSFER`. No new behavior correction/control/training.
- Independent798raw/median/arithmetic/hash checks and125postrun integrity checks
  PASS;22tests PASS. Headway signal is conditional,not absence of all behavior
  information and not proof of phase-action control value. No seed excluded.
- Startup records are99.5% at0.5s resolution. Pre-command observation can lag
  phase application by a tick;transition crossings censored. First-crossing
  observed latency is not automatically the fluid predictor's startup loss.
  Calibration same-movement headway strata128,three styles in118,>=20events/style
  inonly16. Pooledstyle medians are not causalstyle effects or universalcapacity.
- Close H26v1 and retire1633/1634. Next separate measurement-semantic question
  must precede correction design. Preserve original neutral control until a fresh
  prediction gate passes. Fixed reward/actions/OD/routes and final1701-1705 intact.

## H27 source semantics, not new traffic validation

- Human confirms startup/service-rate identifiability before a minimal behavior
  correction. Actual strict executor fixture commands green at3.0s;old
  pre-command observation first sees it at3.5s. Yellow duration may be correct
  while absolute onset is late. Old transition censoring can also miss the
  actual first queued crossing;do not just shift every H26 label by0.5s.
- Existing unrestricted fluid rollout is C(T)=max(0,T-ell)/h;firstfullvehicle
  mass is atell+h. First discrete crossing latency is not ell. Fixture withh3,
  ell1 gives3mass at10s;hypothetical events1/4/7/10give4crossings. This is source
  characterization,not proof of the sole H26 cause or simulated control benefit.
- Sourceaudit7PASS and25jointtestsPASS. Production model/executor unchanged;
  no new fit/simulation. H27 fresh post-command clock/leader measurement frozen
  for1640smoke then1641/1642only. Quota13%short at entry defers collector work
  under the existing rule;no user confirmation is required after capacity reset.

## H27 completed actual-clock measurement: startup is not fluid lost time

- Quota reset allowed32testsPASS,smoke1640PASS and two neutral-only1800s tracks
  1641/1642 complete. All16 legal intersections;collision0,teleport0,updates0;
  unchanged source/config/route/reward hashes. Independent raw5732454checks and
  separate analysis5781039checksPASS. No behavior parameter fit or control test.
- Actual frontmost first latency median1.0s for allthree styles in bothseeds;
  oldpre-command observer lag0.5s.Exactly5985eligible firstdischarges
  retained in8262totalepisodes. Do not globally shift old censored H26 labels.
- 322valid initial-prefix sixcrossing sequences across16nodes perseed;315mixed.
  Homogeneous counts5Calm/0Neutral/2Aggressive fail frozen10perstyle threshold.
  DecisionINSUFFICIENT_SERVICE_INTERCEPT_IDENTIFICATION,not no behavior effect.
 100/966rankintercepts negative,kept. Mixedheadway median2s andinterceptmedian.5s
  are descriptions,not calibrated controller coefficients or causalstyleeffects.
- Current fluid predictor firstcomplete vehicle mass occurs atell+h;actual
  firstcrossing latency tau is not itsell. Do not add triplet startup coefficients
  or install firstlatency into current fluid settings. H27v1 closed,no moreseedscan.
- Next minimal question prospectivelyregistered asH28:identical commonfirsttau,
  1versus3follower-style headways in a discrete initial-prefix count shadow test.
  Fresh1670smoke,1671/1672fit,1673/1674holdout;fitonce,frozen5%predictiveMAEgate,
  not10%control. No neuralarchitecture,style-startuplossfit or livecontrolchange.

## H28 Completed: Shared Startup Does Not Rescue Style-Headway Count Transfer

- Fresh1670 smoke and1671/1672 calibration,1673/1674 holdout all completed.
  Fixed16-node neutral N-MPC acts; predictions shadow only; no neural module,
  reward/action/OD/departure/route/vType change or training. 56 unit tests PASS.
- One fresh deterministic median calibration:6030 first discharges,912 rank4-6
  follower gaps (Calm325/Neutral224/Aggressive363), allcoverage gates PASS.
  Shared firstlatency1.0s, pooledheadway2.0s, styleheadways2.0/2.0/1.5s.
  This is discrete queued-prefix service, not fluid startup-loss calibration.
- Heldout2183 available eligible windows on16 nodes in eachseed,availability100%
  ofeligible observations (not allgreenonsets), all831Aggressive/622Calm/308Neutral
  majoritywindows plus422ties retained. CountMAE0.653687586->0.673843335,
  gain-3.08339%;seedgains-3.81356%/-2.36439%, bothworse. Overpredictionfrequency
  penalty0pp masks increased magnitude:44changed windows,44worse,0better.
- Rawclock/crossing audits11677663 checksPASS, causal audit276542 PASS,
  separatefit66 andgate67 PASS. Collision/teleport/phaseerror/route mismatch0;
  allregistered yellowspans3s, physicalqueue agreement andhashesPASS.
  MethodFAIL is not an engineeringfailure or insufficientcoverage result.
- DecisionFAIL_SHARED_STARTUP_STYLE_HEADWAY_TRANSFER. Conditional follower-gap
  medians do not establish short-window count value; no livecorrection, control
  benefit, dual10% or globaloptimality demonstrated. Failure does not imply no
  physicalbehavior effect. Only two holdoutseeds andone controlledscenario.
- H28v1closed;1673/1674retired fromfit/tuning/selection,formal1701-1705unread.
  No independently justified next bounded hypothesis registered. Fullnegative
  report andmanifest saved inoutputs/behavior_signal_summary/dbh_h28. The same
  heartbeatdbh paused under user-authorized stoprule, no duplicateautomation.
  Do not install another startup/headway fit or extend ranks/windows to rescue
  these holdouts. New research needs independent evidence andnewprotocol/data.

## H29 Architecture and Runtime Integration: Engineering, Not Performance

- Human-directed genuine redesign selects small shared movement-competition
  PFRL DoubleDQN, APC-DDQN/BH-APC-DDQN,2222 parameters each, identical initial
  Q and pooled kinematics/receiving-lane inputs. No startup/headway fit or PPO
  residual. ICML2022 demand/pressure and phase-competition ideas inform the
  design; this is not an exact Advanced-MPLight implementation or optimality claim.
-19 architecture tests followed by runtime/causal/learner tests pass. Original
  fresh1810 paired smoke failed at10s before updates: next-TLS reported link
  incoming lane differs from current physical lane. Explicit fallback recovery
  completed both,27 updates each, but failed the unchanged95% exact attribution
  gate at78.4713%/81.7568%. All logs/failure decisions and source snapshots kept.
- Read-only topology audit:7652 disagreement vehicle-snapshots all same incoming
  edge/native pair, not cross-edge. Prospectively registered observable FIRST-TLS
  intended-movement state for fresh1811, not retrospective physical-map PASS or
  verified future actual turns. Both arms share this simulator-visible intent;
  vType labels remain privileged controlled synthetic input, not field observations.
- H29C2/2 runtime executions PASS,209 raw independent checks PASS; each arm
  train300s/test300s,480 replay transitions/27 optimizer steps,0 eval updates.
  All16 nodes/native4 phases, collision/teleport/route/type/action/short-yellow0,
  queue halting agreement,100% current intended-link availability, same initial
  tensors/raw inputs/Q, BH-only behavior-column changes. No control gains ranked.
- Native PPO trainer averages20 per-tick rewards; H29 smoke used endpoint reward.
  Pointwise Scheme A equality is not temporal parity. Existing smoke checkpoints
  cannot support baseline comparisons. New mean accumulator4 testsPASS, total38
  testsPASS; no original agent/world/trainer/reward/action/route/vType edits.
- Next H29D five-arm native-baseline/mean-reward harness preflight on fresh1812
  registered before implementation. PPO1024 rollout is not weakened for smoke;
  actual software update fixture then live adapter safety/arithmetic gates required.
  Short performance screening needs a separate frozen protocol and fresh seeds.
  Dual10%, strongest-baseline selection and global optimality remain unestablished.

## H29D: Native Temporal Reward Compatibility Passed, Not Control Performance

-Native PPO/MP/N-MPC adapters exercise original classes/settings.42 testsPASS,
 including1024 synthetic PPO samples/64 optimizer steps per actor/critic.
 This fixture is not simulator training and does not reduce native rollout.
-Fresh1812 five-arm preflight5/5complete,416 independent raw checksPASS. Q arms
 480 transitions/27updates, eval0; PPO30samples/node/0updates expected. All native
 phase/action/route/type/safety errors0. Current intent/known synthetic labels100%.
-Per-tick Scheme A and native20tick temporal mean errors0; common actual stopped
 queue and dimensionless speed-loss delay independently reconstructed. Smoke
 values are not ranked. Original agent/world/trainer/reward/net/route untouched.
-H29E separately registered before implementation:50x1800s learning, fresh paired
 endpoint evaluation seeds, unchanged skeleton/style block, explicit exploration
 duration for longer budget. Backbone and behavior-increment gates distinct;
 both must be reported, not attributing architecture benefit to style information.
-No control advantage, final10% evidence or final/global optimality established.

## H29E: Frozen Matched Screen Started, No Comparative Endpoint Evidence Yet

-All49 H29 testsPASS7.042s. Seven new native multi-episode/actual buffer receipt/
 paired-analysis tests alsoPASS7.383s. Actual112source/config/input and2PFRL
 hashes frozen19:58:58.819506UTC before traffic,15unique runs initialized.
-Started20:01:26UTC with2workers under one controller. Train1821-23 and separate
 endpoint1921-23,50x1800s, unchanged original PPO/native reward/route/actions.
 Matched APC/BH have2222parameters and same initialQ; behavior value must be
 additional to no-behavior skeleton gains. Controller audits all ticks and gates.
-First three complete PPO training episodes logged131teleports and0collisions;
 APC logged0/0 in the same monitoring snapshot. This is retained safety evidence,
 not an exception, selected-seed endpoint result or reason to weaken the gate.
 Original1024PPO rollout stays unchanged. No endpoint or comparative result yet.
-Same automationdbh ACTIVE/120min, actual WSL17447MiB available,swap0,
 GPU1902/16303MiB. Frozen maximum2, no extra controller. Shared quota is not
 task cost. Final independent10% and optimality remain unestablished.
-Later20:08 snapshot: PPO6completeepisodes224teleports,APC7episodes10teleports,
 collisions0; PPO first native1024 rollout updated all16nodes, APC1288updates.
 Execution continues the fixed budget; safety eligibility is not rescued or
 relabeled by interim metric gains. Full registered audit will retain this failure.
-22:09 heartbeat:9/15 executions complete,2RUNNING/4PENDING/0FAILED, unique
 controller350 and matched children538BH1822/616PPO1823. Whole-batch raw audit
 and selection still pending. Learned runs41.2-47.2min,stateless46-64s observed.
-Completed test1921 metadata includes PPO157/APC3/BH10/MP4 teleports,neutralN-MPC0;
 test1922 PPO168/APC3/MP0/N-MPC0,all completed collisioncounts0. These adverse
 endpoint records are retained; execution completion is not safety qualification.
 No seed deletion, safety-gate weakening, metric ranking or formal advancement
 while remaining registered jobs are active. Independent raw reconstruction awaits
 completion. Exact hashes stillmatch, no stale/duplicate process or harmfulloghit.

## H29E: One Engineering Failure, Read-Only Review Registered

-At 2026-10-05 00:06UTC, actual WSL process inspection found no experiment,
 controller or audit; state files now show14COMPLETED/1FAILED/0RUNNING/0PENDING.
 BH train1823/test1923 stopped at23:23:11UTC with PermissionError replacing
 status.json.tmp into status.json. Its last printed training episode was37,
 optimizer6657. This is an engineering filesystem error; its external cause
 is not established, and it is distinct from adverse teleport safety records.
-No final BH test1923 is available. Do not substitute two endpoints for the
 registered three seeds, infer a checkpoint or mark the failed slot complete.
 No whole-batch rerun or local recovery is authorized by this review.
-Registered protocol_failure_review_v1.md before raw audit: original frozen
 auditor runs once serially; additional independent partial reconstruction and
 incomplete descriptive tables retain all15slots and missing pairs. Eight
 accounting/decision fixturesPASS. New review source/test/protocol hashes are
 frozen by its registration; original sources/configs/thresholds remain unchanged.
-Launched readonly review00:22:29UTC, observed WSL320,Windowshelper17868.
 Completed-arm necessary safety failure, if independently confirmed, cannot
 be rescued by finishing a remaining seed. Review then closes this bounded
 candidate and pauses the same automation if no new evidence supports a hypothesis.
-AvailableWSL18908MiB,swap0,GPU1584/16303MiB. Shared remaining88%short/39%weekly
 at00:21:42UTC (not task cost). No new training, formal/retired data or Word/PDF.
-00:55heartbeat real processes remain review320/originalauditor422, elapsed
 33min, no controller/learner/SUMO or duplicate audit. Open file is PPO
 train1822/test1922 ticks.gz, compressed position1897361408bytes, showing
 read-only progress rather than stale execution. Both audit logs have no error;
 final artifacts are not yet available. No new method conclusion or rerun.
-Status remains14COMPLETED/1FAILED/0RUNNING/0PENDING. WSL18673MiBavailable,
 swap0,GPU1589/16303MiB, shared83%short/39%weekly at00:55:32UTC. Keep existing
30min monitor; sharedquota changes do not measure this task's precise cost.
-01:25heartbeat: actual reviewer320/auditor422 alive63min, auditorCPU20.9%,
 RSS347136KiB. Open raw input is now APC train1823/test1923 ticks.gz at
94273536compressedbytes; no new errors or completion artifacts. This proves
 progress only, not a final verdict for previously processed records.
14complete/onefailed remains unchanged; no simulation/recovery/duplicate audit.
-AvailableWSL18694MiB,swap0,GPU1589/16303MiB;accountremaining81%short/38%weekly
 at01:25:39UTC, not task-specific expense. Existing30min monitor retained.

## H29E Closed: Audited Negative Evidence, Not Dual-10% Success

-Readonly review finished01:41:57.744986UTC after4760.106s. RealWSL at01:55
 and02:03 shows no experiment/controller/review/auditor. Status unchanged:
14COMPLETED/oneFAILED; not an engineering-complete15run screen.
-Original streaming audit1255checks:1251PASS/four expected completenessFAIL,
 no unexpected arithmetic/hash failures. Failed partial51checksPASS. Total
1623620physicalticks reconstructed across14complete andonepartial record.
 A separately implemented7461-check closure verifierPASS8.499s;14combined
 softwarefixturesPASS. Mean/sampleSD,all240pairs,missing slots,metadata,
 sources and112original+2library hashes independently rechecked unchanged.
-FailedBH has37full trainingepisodes PLUS one10s decision inepisode38:
133220ticks/6661decisions/6658observedupdates,37saved summaries,122teleports.
 Lastprinted37/6657 is not the finalrawcount. Finaltest1923/runtime/replay
 checkpoint missing, preserved FAILED. No fabricated continuation/completion.
 Originalpaired_initial_Q1823FAIL arose from skipped failedruntime; partial
 independent initialQ/physicalsnapshot comparison confirms equality, not drift.
-Necessary safety gate fails APC andBH. APC fullruns teleports121/118/109;
 BH fullruns218/100 plus122infailedpartial. Endpoint APC3/3/0,BH10/3/MISSING.
 No collisions or auditedclock/phase/route/typeerrors, but nonzeroteleports
 disqualify entire arms under the originalrule. OnlyneutralN-MPC is safe on
 allthreeexternalruns HERE; not proof of general baseline/global optimality.
-APC vsneutralN-MPC pairedmean queue gain11.8895% (sampleSD3.6544pp) but
 dimensionlessdelay gain-10.6622% (SD4.2309pp):delay is worse onallthree.
 TTgain1.5221%/throughputgain0.4674% descriptive; these cannot rescue safety
 ordelaygate. Strong improvements against unsafePPO do not establish acceptance.
-BH vsmatchedAPC observedqueue gains-10.5059%/-0.1041%,delay-1.4643%/+5.7238%;
 thirdendpointMISSING. Do not pool asn3. Queuezero/2observedpositive means
 evena positive third givesmax1/3,less thanfrozen2/3increment requirement.
 Control/skeletonbenefit is not behavioralincrement evidence.
-Decision INCOMPLETE_ENGINEERING_AND_FAILED_NECESSARY_SAFETY_GATE closesH29E
 v1. No localtrainingretry merely tofinishalreadydisqualifiedcandidate, no
 confirmation/formal extension orblindarchitecture sweep. No independently
 evidenced newboundedhypothesis is registered; sameautomationdbh nowPAUSED
 viaapp tool, preservingitsgoal/constraints/thread. Fullnegative report:
 outputs/behavior_signal_summary/dbh_h29/h29e_closure_report.md.
-FixedOD/departures/route/vTypes/reward/action16nodes preserved; reserved
 formal/confirmation/retired data unread. Currentdelay remainsdimensionless,
 syntheticstyles privilegedcontrolledinput, firstTLSintent notexecutedturntruth.
 Dual10%, globaloptimality andpublication readiness notestablished; no Word/PDF.

## H30A: Human-Requested Reference-Pareto Dynamics Redesign, Software Only

-New hypothesis: predict paired action-dependent queue/dimensionlessdelay/native
 cost response, then abstain to the joint neutral N-MPC reference unless all
 conservative predictions are nonadverse. No new Q network, PPO loss, service
 headway/startup fit or manufactured10percent objective. It is model-based,
 not an experimentally established DRL algorithm or safe policy certificate.
-39common coefficients are identical across arms;18optional style coefficients
 fit residual only.57nominal slots each, but effective statistical capacity
 differs: mandatory same-capacity label-permutation control is registered.
 Missing labels exactly use no-style model; current synthetic vTypes remain
 privilegedcontrolledinput, not inferred real per-vehicle style from gridshares.
-New44softwarefixturesPASS0.046s; old+new selected regression77PASS1.843s.
 Actual preparation beforefixtures freezes16artifacts; protected112H29inputs
 and2libraries still match. No SUMO, new training, old rerun or formal data read.
-Design review before data catches single-node versus joint-action support gap.
 Preserved validationv1, newv2 requires simultaneous1/2/4/8/16node interventions
 and abstention outside supported patterns/density/receivers. No postholdout
 tuning occurred because noH30traffic exists. Live feature/replay/actuator and
 jointsearch integration remainunimplemented; architecturePASS is not efficacy.
-Exact queue remains mean16incoming stopped-count sums, not per-lane average;
 delay keeps lane/road/node averaging and original speed-loss semantics. The
 source clarification is binding before collector registration. Native reward
 remains20tickmean SchemeA, not redesigned from the evaluation metrics.
-Next autonomous work is causal feature and exact engine/RNG/world-cache/clock
 replay engineering, then separately frozen fresh30100/300s smoke. Its PASS
 only permits registered supervised training/calibration/holdout predictions.
 Neither200ep training nor finaldual10 acceptance is authorized or supported.

## H30B: Fresh Registered Identity-Replay Engineering Underway

-Read real state/processes/resources/shared quota; no active old batch. Initial
 WSL18907MiBavailable,swap0,GPU1490/16303MiB. Shared remaining81%short/33%weekly,
 not task-specific cost. No retired or reserved formal data read.
-Added12+6 current-only feature schema, explicit native engine/RNG and Python
 detector/history/observer/phase-clock cache bridge, independent arithmetic/
 identity auditor and38fixtures. Combined82softwarefixturesPASS0.061s.
 This is not learned prediction, traffic safety or behavior control evidence.
-SUMO official documentation states RNG save opt-in and possible unsaved lane-
 change/car-follow state. Accordingly require ORIGINAL uninterrupted300s source
 versus two restored10s branches at all30snapshots, not just branch agreement.
 No intervention executed; candidate cardinality vectors are features only.
-Actual31source/input hashes, configured WSL-local immutable input copies and
 library/runtime hashes frozen2026-10-06T02:09:56.564023UTC BEFORE engine start.
 Seed30100 only,max1800ticks includingbranches,one worker/900s timeout. Unique
 mutex/controller425 andchild426 observed,not a duplicated old screen.
-Prediction stage remains unauthorized until independent replay/raw metric/
 native20tick reward/source/phase/safety gates allPASS. Exact restore failure
 is collection infeasibility, not proof of absent behavioral traffic effects.

## H30B: Replay Engineering Failed; Independently Verified Bounded Closure

- The uninterrupted seed 30100 reference completed 300 seconds / 600 ticks
  without recorded collision, teleport or route/type violations. No candidate
  intervention, predictor fitting or policy training was executed.
- Restored reference branches were not physically identical. The first numeric
  mismatch was window 0, tick 1: vehicle 0.0 acceleration 2.5379730958957225
  versus 0.0 and speed 1.2689865479478613 versus 0.0. Engine, rebuilt metrics
  and cache digests diverged despite saved RNG and explicit Python restoration.
- At window 3, replay_a tick 11 / time 36.0 seconds, SUMO reported colliding
  vehicle IDs ['2.0', '2.2'] and teleport-start ID ['2.2']; these are vehicle-ID
  counts, not two distinct crash events. Route/type errors remained zero.
  The necessary safety gate stopped the child after 50.108636716 wall seconds.
  Only 732 / 1800 ticks and 36 / 90 interval receipts exist: source 600,
  replay_a 72, replay_b 60. Partial windows, original traceback and absent
  raw_result.json are retained, not filled or marked completed.
- Original independent audit remains ENGINEERING_INCOMPLETE: 18022 checks
  passed, 598 failed, including 538 tick-pair component mismatches. Maximum
  metric / feature reconstruction error was 8.326672684688674e-17 /
  3.3306690738754696e-16. Accurate arithmetic does not establish valid replay.
- A separately registered read-only verifier ran seven fixtures and rebuilt
  the existing 732 ticks, all 36 completed reward intervals and all 538 pair
  mismatches without another SUMO run or importing the original comparator.
  Its 3247 checks passed / zero failed; original audit hash, 31 frozen inputs,
  three native libraries, protected historical inputs and 75 synchronized
  files matched. This PASS verifies negative evidence, not the original gate.
- The specific internal serialization cause is UNKNOWN. The current paired
  label-collection mechanism is unusable under the frozen identity rule;
  this is not evidence that H30 behavior residuals help, hurt or have no effect.
  H30C fitting, holdout, action-value, closed-loop and formal stages remain
  unrun and unauthorized. No retry, unpaired substitute or threshold change.
- Existing dbh was paused through the app tool under the registered stop rule;
  saved automation.toml independently confirms PAUSED with the same thread,
  schedule and research constraints. No controller, child, auditor or analyzer
  remains alive. Post-check WSL available 18910 / 19669 MiB, swap 0,
  GPU 1508 / 16303 MiB. Shared quota remaining 62% short / 30% weekly at
  2026-10-06T02:17:54Z; account-wide changes are not task-specific cost.
- Closure report: outputs/behavior_signal_summary/dbh_h30/h30b_closure_report.md.
  Original audit and separate failure_closure_v1 records remain intact. No
  control gain, behavioral increment, dual-10% result, optimality or publication
  readiness is established. Old closed / retired / reserved evidence remains
  untouched. No Word/PDF was generated.

## H31A: Human-Authorized New Constrained Policy-Learning Candidate

- Human asked to redesign after H30B closure. H24-H30 and B24-B28 remain closed;
  no old SUMO rerun, snapshot substitution, reserved traffic data or threshold
  adjustment was used. New R-CVPO / BH-R-CVPO follows constrained variational
  policy learning (ICML2022 CVPO), not Q-learning, a PPO-logit residual, a service
  table fit or the failed paired snapshot response model.
- Intended mechanism is fresh continuous reference demonstrations, imitation
  warm-start, three separate reward/queue/delay expected-policy critics and
  cost-constrained probability targets followed by guarded actor fitting.
  Reward is not changed. The SMALL optional behavior head conditions the same
  phase representation, rather than adding another deep module. Cost bounds
  from sampled learned critics are NOT physical or sixteen-node safety proofs.
- Prototype has 432 nominal parameters per arm, byte-equal initialization,
  separate actor/critic trunks, exact missing-label zero input and full optimizer
  rollback. Same-capacity label-permutation control remains mandatory: equal
  nominal slots do not equal effective capacity; backbone/constraints/imitation
  improvements cannot be called behavior benefits. Synthetic vType labels are
  privileged controlled inputs, not observed real per-vehicle driving styles.
- Original pre-fixture registration froze inputs/libraries; 37 tests PASS and
  164 protected checks PASS. Independent review preserved 231 PASS / 1 FAIL:
  numeric seed31001 fixture1 had a feasible inactive-KL optimum, but L-BFGS-B
  prematurely converged. Cost excess 0.0002883 and dual gap about0.0030994 were
  correctly rejected by the original solver. It never output an unsafe target.
- Recovery1 added a single reward-LP boundary certificate, retaining the .02
  KL budget, 1e-7 cost tolerance and relative1e-6 dual-gap gate. All eight original
  examples matched independent primal optimization, but one added duplicate-
  state case failed (46/47 tests). Degenerate LP extreme targets exceeded KL;
  correct abstention is retained. Its review284/2 records software/test-accounting
  failure, not invented success or a traffic method failure.
- Final registered recovery2 exactly ties identical anchor/reward/two-cost rows
  and sums weights. Jensen's KL convexity preserves the attainable objective;
  no approximate pooling of unlike intersections/inputs. All SAME47 assertions
  plus three exact-tying assertions PASS (50total). Independent review345checks
  PASS/zeroFAIL, retaining the original failure and independently reconstructing
  the boundary dual certificate and weighted expansion. 216protected checks and
  all current source/library digests unchanged. This is SOFTWARE ONLY.
- No live H31 feature mapper, teacher collection, behavioral cloning, validated
  traffic critic or full learner exists yet. ZERO new traffic/training runs.
  H31B implementation and separate concrete pre-simulation registration are
  next; unsupported-action estimates cannot be declared validated by algebra
  tests or used as reliable E-step costs. No direct50/200ep authorization.
- At05:16:48UTC real WSL research process query was empty; available18899/19669MiB,
  swap0, GPU1602/16303MiB. Shared usage remaining39%short/26%weekly, not exact task
  cost. Resume/update SAMEdbh after human new-design authorization, ACTIVE,
  same30min schedule/thread; prompt now gates H31 instead of reopening H30.
- Full design/results/boundaries: outputs/behavior_signal_summary/dbh_h31/
  h31a_redesign_report.md. No safety, behavioral control gain, dual10% result,
  global optimality or publication readiness has been established.

## 2026-10-06 H31B1: fresh current-feature/native metric reference probe PASS

- Registered single seed31100,300s/.5s,600ticks,30decisions,all16 native4phase
  reference-only probe; one worker,900s cap.72 source fixtures PASS,108 source/
  input hashes and248 protected checks frozen before traffic. WSL-local runtime
  state and hash-verified output copies avoid assuming Windows file replacement
  behavior; this does not identify the cause of the old H29 file-lock failure.
- Controller completed06:02:28.288513UTC. Independent raw reconstruction174216
  PASS/0FAIL confirms native mean20tick SchemeA reward, current features,
  real stopped queue,node/road/lane signed delay,action/phase clocks and unchanged
  route/type. No collisions/teleport starts; completed and unfinished trips kept.
  Intended current firstTLS coverage1.0 over9143 mass,no exclusions. Synthetic
  vType information remains privileged controlled input, not real classification.
- Model weights unchanged,updates0. This verifies a reference-only ENGINEERING
  harness, not student control safety, validated critic support or efficacy.
  Teacher31101/31102,student31103 and all later stages still need registration.
- A real compatibility issue was measured:590 negative tick-node speed-loss
  delays, although aggregate network means positive. The nonnegative delay
  critic output cannot fit original signed labels. Do NOT clip labels, change
  delay units, reward or rankings. Next H31B2 is a separately registered small
  signed-return software interface: same432 model slots, unchanged queue head,
  original signed delay head, exact equal translation of sampled costs/budgets.
  No new physical bound, service parameter fit, critic support claim or traffic.
- Resources after probe: no active WSL research processes,18896/19669MiB
  available,swap0,GPU1636/16303MiB. Shared remaining97%short/22%weekly after
  natural short reset at06:08:16UTC; account-wide changes are not task fees.
  Full report: outputs/behavior_signal_summary/dbh_h31/h31b1_current_feature_report.md.

## 2026-10-06 H31B2: native signed-return software interface PASS

- Keep observed negative delay labels and evaluation unchanged; queue output
  remains nonnegative while reward/delay outputs linear. Same432 slots and
  missing-label fallback. Exact equal sampled-cost/budget translation preserves
  the variational problem; outputs independently restored to original units.
  Expected-next-policy native20tick targets have gamma.99 and terminal0,
  not a max-action backup. Real unsupported estimates still abstain.
- Original27/30fixturesPASS,3 dtype errors before update kept. Registered
  recovery1 fixes only scalar dtype but fresh subprocess fails MKL import order
  BEFORE testing; also retained, no manufactured30test pass. Recovery2 imports
  numpy first, inherits SAME30 assertions/helper; no new solver or relaxed gate.
- Latest registered06:19:18.441016UTC,30/30PASS,440protected checks. Independent
  signed direct-primal/targets/nonemptyoptimizer+fullmodelrollback review170/0,
  original72regressions PASS at06:19:49.276915UTC. This is software compatibility
  ONLY. Real critic support, teacher imitation safety, behavior gain and dual10%
  remain unverified. No teacher/student trajectory collected or traffic fit.
- Next H31B3 implementation and actual pre-traffic registration for fresh
  teacher31101/31102; no replay of31100 or old datasets. Missing per-state/action
  support is a stop/abstention, not validated by global counts or neural estimates.
  Full report: outputs/behavior_signal_summary/dbh_h31/h31b2_signed_return_report.md.

## 2026-10-06 H31B3: fresh teacher safety assumption fails; no learner fit

- Registered fresh31101/31102 each1800s,all16/native4phase,max2worker;116/116
  fixturesPASS,141source/input hashes and487protected checks. No old source edit.
- Both references stopped at FIRST native teleport:31101 vehicle4.169 at1719.5s,
  3439ticks/171full intervals;31102 vehicle12.85 at1653s,3306ticks/165intervals.
  Both collision0/route-type0/learningupdates0. Actual6745ticks,25partialticks,
  not7200. Retain2FAILED; do not silently replace eitherseed or fit safe-labelled
  partial teachers. Generic raw FAILED_ENGINEERING is substantive reference
  necessary safety failure here, NOT a demonstrated infrastructure outage.
- Original independent raw reconstruction7524779PASS/5FAIL and7149964PASS/5FAIL.
  Exactlyfive each: incomplete raw/tick budget/intervalbudget/complete intervals/
  zero safety. Feature/maxnative error~5.95e-8/7.11e-15,intent1.0,exclusions0.
  Negative tick-node delay446/918 retained. No reward/metric/phaseclock/hash drift.
- Additional preregistered bounded read-only receipt review1980PASS/0FAIL,
  487oldprotected rechecked, independentlast41ticks andlast20nativeintervalerror0.
  This confirms the FAILURE, not an experimentPASS. No original fullaudit rerun.
- No passive fit/scales/costbudget/checkpoint/student/screen/confirmation/formal
  executed. Teacher-only primitives/software are not unsupported critic support,
  whole-network student safety, behavior gain or final dual10% evidence. The
  untrained H31 policy was NOT tested for efficacy and is not falsified by this
  reference's failure. Teleport root cause remains unknown.
- Close this registered reference-teacher/warmstart direction. No independently
  evidenced already-registered safe successor is available; bounded stop and
  pause SAMEdbh instead of blind architecture/reference swap or gate relaxation.
  Full report: outputs/behavior_signal_summary/dbh_h31/h31b3_teacher_negative_evidence_report.md.

## 2026-10-08 H32A: new human-authorized Pareto/asymmetric PPO hypothesis

- New explicit human redesign request permits a NEW bounded direction, not
  retries of H24-H31 or old reserved data. PPO is the strongest reproduced
  comparator in B22/B23's set, not globally best or safety-certified. H31's
  reference failure does not test an untrained learned policy's efficacy.
- Select PA-PPO/BH-PA-PPO: all16 independent native-sized128/128 physical actors;
  three-return value critics with zero-init12x3 training-only style branch.
  Deployment actor is behavior-blind. This is a privileged TRAINING estimator
  hypothesis, not an online behavior-input action-response claim. Synthetic
  type labels remain controlled inputs, missing exact0; same-capacity current
  vehicle-label permutation mandatory despite matching nominal slots.
- Direct two-cost clipped policy loss and exact unit-gradient common direction;
  one tentative Adam update, actual displacement/two losses/native reward
  surrogate/entropy/KL guard, complete model/both nonemptyoptimizer rollback.
  Original environment reward/action/routes/types unchanged; policy LEARNING
  OBJECTIVE explicitly changes. Apply equally to neutral/BH so backbone
  optimizer benefit cannot be called behavior benefit. Signed delay not clipped.
- Official ICML2026 Informed Asymmetric Actor-Critic verified at PMLR306/ebi26a,
  plus ICLR2025 C-MORL and classical NeurIPS2018 multiobjective work. These
  motivate the hypothesis, do not transfer performance/theorems to our GAE or
  traffic. No teacher, unsupported action-return oracle or snapshot collector.
- Preregistered2026-10-08T05:34:58.741732Z before source execution.39/39 testsPASS
  and1033/0 independent explicit GAE/grid/model/transaction checks.280 prior
  source/input/library SHA unchanged.37291 slots/node,596656/all16 each arm.
  Accepted synthetic transaction three losses1->.9986770749, actual dots both
  -.0013246925; reward-opposed transaction rejected and both optimizers restored.
  These are fixture losses, NOT traffic metrics, physical safety or control gains.
- Simulation0ticks/trafficupdates0. No complete real-runtime PPO learner yet.
  Next only implement/source-test H32B actual features/native rewards/global-cost
  broadcast/true updates; any traffic needs separate actual pre-data registration.
  Reserved H32 screen/confirm/formal remain unread/unauthorized. No dual10% proof.
- SAMEdbh resumed ACTIVE on new human authorization,30min source-stage followup.
  Real05:38:10UTC researchprocess0,WSL18861/19669MiB available,swap0,
  GPU1632/16303MiB. Shared short/week remaining66/95%, not task precise cost.
  Report outputs/behavior_signal_summary/dbh_h32/h32a_redesign_report.md.

## 2026-10-08 H32B1 software and H32B2 actual interface advancement

- Native PPO source retains a1024 buffer across episode resets; original GAE
  does not distinguish time-limit reset from true terminal. New EXTERNAL
  BoundaryAwareNativePPO keeps its original train optimizer/settings and cuts
  GAE at explicit resets, bootstrapping truncations. Original core untouched;
  historical PPO results are NOT retrospectively represented as corrected.
- Ragged all16 native observations, causal current-label aggregation/permutation,
  complete20tick original rewards/global stopped SUM/signed delay broadcast,
  immutable on-policy endpoints/SHA and64 all16 transaction attempts implemented.
  Source fixtures are not traffic evidence. Learning objective change disclosed.
- Original import failure preserved. Import-only recovery1 ran66/69 PASS with
  3 source fixture errors: hand delay-.1 should be-.2;3 separately batched
  successive values differ by at most5.960464477539063e-08 while physical values
  match. Final bounded recovery2 changes generators only to causal one-row/cache
  semantics; no production model/helper/assertion/gate edits. SAME69 PASS,
  independent explicit sums/targets/optimizer accounting2277/0;306 SHA protected.
  Software1024-row candidate64 attempts/64 commits, original native optimizers
  64 minibatch steps. Original failure registrations/logs remain immutable.
- Separate actual300s probe32101 preregistered06:45:39.297177UTC;600 ticks,
  30decisions,31 current/next frames, all16 intersections, no fit/teacher/updates.
  Fresh native actor/trunk/reward-head copy and neutral/BH/permutation initial
  bytes equal. Native PPO/shadow greedy actions equal neutral actions.
  WSL-local state/claim/controller lock, input/output SHA synchronization.
- Actual local dimension16 at all16 nodes. Candidate38315/node and613040/all16
  nominal slots, not the37291/596656 dim12 software fixture counts. No effective
  capacity equality claim; permutation remains required for behavior evidence.
- Actual audit174341/0 checks, native configuration9/9 tests. No collision,
  teleport, route/type or phase-clock error; metric maxerror1.11e-16, feature
  maxerror2.90e-08. Current intended movement coverage100% over10510 OBSERVATIONS,
  exclusions0. FirstTLS intent is not realized future turn, synthetic vType is
  privileged input not real observed style.470 negative local delay ticks kept.
- Short untrained evaluation has95 completed/660 unfinished vehicles, completed-
  only travel time109.073684s. Censoring retained; not ranked or used as control
  superiority. Engineering evaluation has0 traffic updates and does NOT prove
  learned-policy safety or any dual10%/behavior control benefit.
- Next WORK is separately preregistered H32B3 native1024 genuine update harness,
  not immediate50/200ep. plan_genuine_update_probe_v1 is PLAN_ONLY until actual
  source/config/input/library/budget freeze. Native PPO/PA/BH/permutation,
  six1800s episodes+300s eval; preserve reset masks/cache/64attempt accounting.
  No old trajectory fitted;32102/allscreen/confirm/formal remain unauthorized.
- Real06:50:37UTC no active researchprocess,WSL18868/19669MiB available,swap0,
  GPU1638/16303MiB. Shared short/week remaining38/90%, not task-precise cost.
  Samedbh30min monitor continues, no duplicate. State/log/report updated.

## 2026-10-08 H32B3 source gate and actual registration

- New real-update runner/recording/streaming auditor preserve original core and
  original frozen H32 model/guard. Source v1 retained19/21PASS, one fixture error
  (negative queue predictions) and one independent-audit scalar reset failure.
  No traffic occurred during that failure. Learner's tensor GAE was not faulty.
- Versioned recording_recovery1 only assigns a new scalar zero carry at reset
  in independent audit and generates legal positive queue predictions in the
  software fixture. SAME21assertions plus one scalar-forward witness22PASS,
  independent explicit forward/transaction/nonempty rollback616PASS/0FAIL.
- Actual32102 four-arm configuration/input/library/untrained initialization SHA
  frozen2026-10-08T07:23:00.297303Z BEFORE traffic. Max2workers/CPU1thread,
  six1800s training plus300s evaluation, one1024round/56residual rows per arm.
  Native64steps/node vs candidate64globalattempts explicitly differ in compute.
  Actual safety/update/evaluation remain unverified at launch; no control gain.

## 2026-10-08 H32B3 bounded initialization failure and verified stop

- All four registered arms (native PPO, PA, BH, same-capacity permutation)
  failed fresh32102 at simulation1033.0s when vehicle1.89 teleported. Each has
  2066actual ticks,103complete intervals,104frames and ZERO optimizer updates.
  The103complete all16 action vectors are identical across all four arms.
  This is a necessary INITIALIZATION safety failure, not a trained-policy
  efficacy test and not evidence that behavior information lacks control value.
- Registered safety gates were not weakened. No seed was removed/replaced,
  no failed arm rerun and no partial buffer flushed to manufacture an update.
  No collision/route/type/phase-clock violation was observed before stopping.
  Teleport root cause remains unidentified; no resource/OOM/hash fault is
  supported by these receipts. All four failing traces and original FAIL remain.
- Original streaming audit reconstructs metrics/rewards/clock/features and
  verifies hashes:3363070checks PASS,20necessary-gate FAIL. Each arm has exactly
  five failed checks: incomplete budget, teleport safety, missing update round,
  absent56-row residual and actual optimizer updates absent. These expected
  failures are not arithmetic failures and do not authorize screen/confirmation.
- A separately registered bounded read-only receipt review (not another full
  audit/simulation) verifies2802checks/0FAIL, including84last rawticks, hashes,
  all103action vectors, exact original failures and partial censoring scope.
  Review finished2026-10-08T07:30:39.475244Z; negative receipts verified.
- Every arm has1477CURRENT unfinished vehicles at its last rawtick; IDs retained.
  Empty completed-episode summaries are not zero censoring. Completed total and
  completed-only travel time are UNAVAILABLE_IN_PARTIAL_RESULT, not invented.
  Signed delay302negative local tick-node values per arm kept. Last queue43.375
  and signed speed-loss0.3380244256 are single-tick receipts, NOT test endpoints
  or evidence of comparative superiority. Delay is dimensionless, not s/car.
- H32B3 closed with0COMPLETED/4FAILED/0RUNNING/0PENDING. Total8264new ticks,
  H32cumulative8864includingB2; actual traffic updates still0. No control gain,
  behavior increment, safe trained comparator or dual10% established. H32
  learning hypothesis remains UNTESTED, rather than refuted by preupdate failure.
- SAMEdbh automation update tool confirmed PAUSED. No newly evidenced bounded
  successor is registered; no new traffic/screen/confirmation/formal authorized.
  All reserved screen/confirmation/formal and old protected seeds remain unread.
  Report outputs/behavior_signal_summary/dbh_h32/h32b3_negative_evidence_stop_report.md.
- Real07:36:11UTC no research process; WSL18903/19669MiB available,swap0,
  GPU1635/16303MiB. Latest07:30:40UTC account shared remaining14%short/87%weekly,
  not task precise cost. No purchase/redemption. No Word/PDF or optimality claim.

## 2026-10-08 H33: New Human-Authorized Redesign, Not an Old-Batch Retry

- Human asked for redesign from accumulated failures. Separate engineering,
  initialization safety, prediction, screening and independent control evidence.
  H32's identical first103actions/0updates teleport is NOT a learned-policy or
  behavior-effect refutation. Its actual cause remains UNKNOWN. No old batch,
  failed seed, heldout, checkpoint, teacher or large audit was rerun/read for fit.
- Registered SD-PPO/BH-SD-PPO source-only architecture: common physical governor
  before sampling, current actual no-discharge clocks and receiving occupancy;
  single native SchemeA reward/PPO objective. No pressure-logit/service prior,
  fitted style headway/startup, oracle, teacher or Pareto-gradient optimizer.
  This is a falsifiable alternative, NOT a proved repair of H32's teleport.
- BH conditions the actor on12current stopped-vehicle label x observed-duration
  contrasts, with a zero-init12x128 projection; both arms receive the same28D
  physical/service features and common critic. Missing terms exactly0 for the
  same common weights, not equivalence of independently learned policies.
  Synthetic vTypes are privileged controlled labels, not real-driver calibration.
  Nominal42629/node and682064/all16 per arm; effective capacity is not equal
  merely because nominal counts match. Same-capacity label permutation required.
- Original action IDs/phases/3s yellow/10s decision grid/reward/OD/departures/
  routes/vTypes untouched. Executed POLICY SUPPORT changes, disclosed separately.
  Governor gains must be separated from BH gains. Native reward not ranked.
  Queue remains mean16incoming-node stopped SUM(speed<.1), delay original
  signed dimensionless lane-road-node speed loss, not seconds; negatives retained.
- Freeze15:53:53.482923UTC before execution.33software fixtures PASS; explicit
  independent NumPy probabilities/entropy/PPO clipping/gradients/support/static
  mapping/hash review1674PASS/0FAIL.90protected+9source+2library file hashes match.
  Nominal model counts and neutral/BH/permutation initial tensors/outputs verified.
 11.8523s total subprocess budget, ZERO traffic ticks/actual traffic updates.
- Static repaired network has16TLS/four native green phases each,192connections;
  64have no uppercase-G protected phase. They are NOT omitted from queue metrics
  or made controllable by changing definitions. Overdue permissive-only/blocked
  movements or receiving/dwell conflicts cause explicit infeasibility, not bypass.
  Current receiver occupancy is not future joint-space reservation. No physical
  safety, complete live learner, control benefit or dual10% is established.
- Source registration/docs remain immutable. Design step4 is interpreted as
  choose oldest overdue FIRST, then require its protected/receivable support;
  do not skip an infeasible oldest queue. Explanation recorded in the report.
  Engineering choices10s/120s/.9 are preregistered, not learned or safety bounds.
- Next: fresh causal movement/discharge/receiver telemetry implementation and
  independent tests, then separate actual H33B registration BEFORE any traffic.
  Full1800s untrained gate proposed33101, not automatically authorized by A.
  Only later qualified actual updates may authorize paired screen/fresh/formal.
  All reserved old/new test/formal seeds remain unread. No 50/200ep launched.
- SAMEdbh/name/thread resumed ACTIVE for the newly human-authorized bounded
  direction,30min quiet checks; tool confirms. No duplicate automation, old
  failures remain closed. No code in original agent/world/trainer edited.
- Real15:58:05UTC no research process; WSLavailable18880/19669MiB,swap0;
  GPUshared3452/16303MiB,13%utilization. Shared remaining48%short/76%weekly
  versus initial64%/79%; not exact task expenditure. No purchase/redemption.
  Reports outputs/behavior_signal_summary/dbh_h33/h33a_redesign_report.md.

## 2026-10-08 H33B causal source PASS, registered initialization FAIL, bounded stop

- Continued the registered H33 next step, not a new architecture sweep. No old
  batch, retired/formal data, teacher, checkpoint or replay audit was rerun/read.
  Initial real WSL research processes0, available18892/19669MiB,swap0; shared
  account remaining43%short/76%weekly, above the new-work threshold.
- Frozen H33B1 pure causal telemetry passed16fixtures/889independent checks.
  Runtime16TLS/192movement mapping, observed incoming->via discharge, current
  firstTLS intent, receiver occupancy percent/100 and cumulative observed stopped
  duration were tested. Green/disappearance/lane change alone never discharge.
  101protected+6newsource SHA unchanged,10.170585903s source subprocess budget.
  This was software evidence only, not a complete controller or control gain.
- Separately preregistered H33B2 actual33101/full1800s/3600ticks/all16/oneworker,
  CPUone thread, no updates. Freeze17:00:03.296352UTC includes111actual files,
  107inherited protected,6library entry/binary,7runtime/input/initialization SHAs.
  Eight configuration/independent formula fixtures PASS before traffic. WSL-local
  exclusive state/controller claim, input/output sync checks, native warnings ON.
  Original agent/world/trainer/OD/depart/routes/vTypes/reward/four phases unchanged.
- Actual run stopped at910s/1820ticks/91intervals, zero updates. Oldest overdue
  J7:9 had8stopped cars, no-discharge136.5s after last reset773.5s, maximum observed
  stopped223s, occupancy0.00004603523090662194. Four native characters s/s/s/s:
  no protectedG action. Frozen governor raises OVERDUE_MOVEMENT_HAS_NO_PROTECTED_ACTION.
  It did not skip this queue, ignore64permissive-only connections or fail open.
  This is necessary initialization feasibility failure, NOT engineering crash,
  learned-policy/behavior refutation or proof no legal permissive service exists.
- All preserved ticks: collision0/teleport0/unknown intent0/discharge disagreement0;
  actual incoming-to-via events4592/direct fallback0. Those partial observations
  do not constitute the required full1800s safety PASS. BH/permutation were only
  zero-init equal-output shadows; no behavior increment was measured.
- Frozen independent streaming arithmetic/hash review16298456PASS/0FAIL; separate
  closure crosscheck259PASS/0FAIL. Scalar checks are not statistical sample size.
  Preserved287negative signed-delay node rows,941completed/1451unfinished trips,
  censored completed-only TT316.5239107332625s. Partial queue23.04677197802198 and
  signed dimensionless delay0.26757408017721745 are accounting only, not rankings
  or gains. Queue is mean16incoming-node stopped SUM(speed<.1), never per-lane.
- Original WSL runtime and all17synced receipt file hashes retained. No discarded
  seed, invented missing interval/metric, changed deadline/phase, new training or
  recovery. Run87.312275177s/audit37.508209146s, finished17:02:40.112630UTC.
- CLOSED H33v1: no33101retry, no33102updates, screen/confirmation/formal unread
  and unauthorized. No independent evidence-supported registered successor.
  Negative report outputs/behavior_signal_summary/dbh_h33/h33b_negative_evidence_stop_report.md.
  SAMEdbh automation PAUSED by tool, retaining name/thread/30min schedule/quiet
  notifications. No duplicate monitor. Final dual10% remains unestablished.
- Real17:06:21UTC processes0, WSLavailable18912/19669MiB,swap0; sharedGPU1772/
  16303MiB,2%. Quota86%short/72%weekly after observed short reset, not exact task
  costs. No purchase/redemption. Stop is methodological, not resources/quota.

## 2026-10-09 H34: new native-actuation-domain hypothesis

- Human "continue" reopens bounded research, not the closed H33 batch. Source
  topology plus official SUMO state/request semantics motivate a separate domain
  correction: native all-four `s` permissions cannot be directly turned into `G`
  by any of the original four actions. This is not physical absence of indirect
  shared-lane/receiver/network effects, and does not rescore H33 as PASS.
- H34A freeze ran 20 fixtures, independent sumolib junction-index/foes mapping
  and explicit support checks2293PASS/0FAIL. 192 connections comprise128DIRECT,
  64INVARIANT_PERMISSIVE_NO_SIGNAL_FOES,0unsupported. Source tests are not samples
  or actual traffic evidence; zero simulation ticks/updates at this stage.
- New AD-SD-PPO/BH-AD-SD-PPO retains the single-return small PPO model and original
  reward/actions/phase/source. Mask applies deadline/dwell/receiving rules only to
  DIRECT native movements; all invariants remain in all metrics/features/events
  and explicit every-tick alarms. No all-movement service/safety guarantee.
- Separately registered H34B fresh34101/all16/full1800s/3600ticks/CPU1worker with
  zero updates, neutral greedy plus equal zero-init BH/permutation shadows. New
  configuration/raw/auditor/hash gate required. No old batch, checkpoint, fit,
  heldout, teacher or final-stage seed read; 34102updates not yet authorized.
  Source protocol/settings in experiments/h34-native-actuation-domain/.

## 2026-10-09 H34B: necessary native safety failure, not trained-policy evidence

- New gate actually frozen08:56:31.102282UTC:117actual/147protected/10library/
  7runtime hash-group entries (overlap), configuration10PASS. No traffic before
  freeze/tests. Fresh34101 intendedfull1800s/all16/CPU1worker/0updates.
- Child stopped1658.5s/3317ticks at one actual teleport12.102; native warning
  yield lane-E12_2 time1658.00 retained. Encoded3316ticks/165completeintervals/
  166decisions. 0collision/unknownintent/discharge mismatch;10090actualvia/0direct.
  This fails necessary zero-teleport and full-horizon gates. No recovery/retry.
- Frozen streaming39530917scalar arithmetic/hash checksPASS/0FAIL and separate
  closure312PASS/0FAIL. Scalar counts are not sample sizes. All17sync receipt
  hashes and originals retained. Source/accounting PASS is NOT safety PASS.
- Preserved14529invariant alarm rows/707overdue flags,121negative signed delay
  node rows,2299completed/1969unfinished and censoredTT434.9573727707699s.
  Partialqueue37.77954476936991/delay0.3222508734316027 accountingonly, not gains.
  Same stopped-node SUM and signed dimensionless delay; no missing values filled.
- Final window witness:1658.0s J16:5 red, protectedaction1; nodegreen3age245.0s.
  Last1650decision maskonly3 chose urgentJ16:8. LastencodedJ16:5 retained6stopped,
  no-discharge299.5s/oldestobservedstop713s/receiver0. This suggests inspecting
  grant fairness versus actual clearance; complete cause of yield gridlock and
  benefit/safety of a replacement scheduler NOT established. No coefficient fit.
- Closed H34v1, no34101retry/34102updates/longscreen. Zero-update untrained neutral
  failure is NOT trained policy or behavior increment refutation. No validated
  registered successor; pause SAMEdbh, no blind sweep. Report h34b_negative_evidence_stop_report.md.
- Postreview realresearchprocesses0; WSL19007available/19669MiB,swap0; sharedGPU
  865/16303MiB3%. Sharedquota36%short/61%weekly; not exact task spending. Resource
  and quota were adequate: stopping is a necessary physical-safety decision.

## 2026-10-12 H35: user-specified behavior -> individual prediction -> signal efficiency

- Human explicitly authorized executing the individual-arrival/start/release idea.
  This mechanism is user provenance; model selection and gates are AI proposals.
  New H35 does not reopen H24-H34/B24-B28 or infer trained behavior failure from
  the old zero-update safety failures. No old data/checkpoint/heldout is refitted.
- Actual real-behavior provider offers grid-time proportions, not persistent
  individual driver IDs. Fresh simulation can associate vehicle ID/current state
  with syntheticvType labels. These are privileged controlled inputs, not measured
  driver classifications. Existingprofiles differaccel/headway/speed and do not
  specifydifferentstartupDelay; do not altertypes to manufacture an effect.
- New causal23physical+3style input, fixed10s labels:near-stopline20m arrival,
  actualoriginal-intent incoming-to-via release, initiallystopped start>=.5m/s.
  Non-events remain censored/restrictedtime10, not true arrival10. All eligible
  CURRENT cohort retained, not success-only windows/future departures/features.
- Source14fixtures/1602independent equationsPASS;no traffic at this stage.
  NativeMaxPressure fixes collectioncontroller, physical/BH/currentlabelpermutation
  share identicalsupervised HistGradientBoosting settings (not a new DRL loss).
  Freshsmoke35100/300s then train35101/02,calib35103,freezeonce beforeheldout35201/02.
  Safetyandrawarithmeticauditnecessary; no closedloop or RL/formal authorized yet.

- Original35100fails0recordedticks/0fit because serializeddictlayout violates
  collect_tick NativeMovement contract. Originalfailure andmissinginitialrawaudit
  retained. Boundedruntime_recovery1restoresonlytypedtransport,9fixturesPASS.
  Fresh35110smoke600ticks/3045rows/958457rawchecksPASS;no35100retry.
- NativeMPfull train35101/02+calib35103 eachfailteleport1 at565.0/505.0/571.5s.
  Recorded1130/1010/1143ticks,9606/7742/9809complete rows;originalrawarithmetic
  2899655/2394832/2951131checksPASS/0FAIL,methodcollectorqualificationFAIL.
  No fitting/heldout read. This cannot refute untrainedprediction/behaviorvalue.
- One separatelyregisteredmeasurementalternative usesoriginalnativeFixedTime30,
  notnewalgorithm performancecredit or weakbaselinecontrolranking. Newfresh
  smoke35120/300s thentrain35121/22/calib35123 andheldout35221/22. Sameimmutable
  labels/features/HGB/gates/inputs,0RLupdates andmax2workers. Existing source
  semantics reused withSHA, oldpartialsneverfit. Registered13:14:08.538516UTC,
  9collectorfixtures and1146145freshsmokechecksPASS; fulltrain/calib nowrunning.

## 2026-10-12 H35 completed prediction result and source-scaled supplementary scope

- FixedTime qualification6/6completed,18600ticks,0collision/teleport/route/type/
  phase errors. Source/raw clock/currentfeatures/labels/censoring/nativeSchemeA/
  signed delay/unfinished counts independently verified; repeatedwindow counts
  are not independentn. Train196495/calib98152/test98121+98954individual rows.
- Onefit18actualHGBmodels(32.900765257s), SHA17adbfe008c3c775d360e9eba0eb564400cecf3a2f0c320adbfcb006abbf8f1f
  frozenBEFOREnewholdout35221/22. Allthree arms arrival/release estimates identical;
  releasecohortMAE0.071219206/0.074854680,pairedBHgain0/0%,mean0%;nonebeatperm.
  Startuprestrictedtime slightlyworseBH. RegisteredpredictiongateFAIL retained,
  noBHroad-efficiency/controller/RL/formal benefit ordual10% claimed.
- Independentsource-style inputcolumns actuallynonzero; actuallearnedtree splits
  use0stylefeatures for5of6BHheads,6splits onlystartup-timehead. Physicalv/a/gap
  mayalreadyencodebehavior;redundancy isplausible,notprovedgeneral irrelevance.
- Read-only outcome review4303PASS/18FAIL retained: all18failuresfroma checker
  defaultdict missinginstalledquantile=None. Localversionedreview addsONLYthat
  expecteddefault;oldmodels/data/gates unchanged,4324PASS/0FAIL. Rebuiltactual
  treeforward,trainingrow-key SHA/calibquantiles/allpairedmetrics/chronology.
- H35scope waslast200m/10s. SOURCE ONLY sourcegeometry192lanes median982.475m/
  70.7325414s free travel, not an oldholdout-selected window. SINGLEsupplementary
  H36longarrival region>200m, horizonceil(median/10)*10=80s, sameHGB/noNNexpansion,
  newknown-nativeFTplan2features andfreshreservedseeds. H35heldoutsnowretired.
- H36source10testsPASS,24clockcasesx160frames replayactualNativeFTaction and
  strictWorld sourceonmocks.0traffic;mocksourceagreementisnot livequalification.
  Nextimplement/independentlytestactualruntime thenfreezeinputs/budgets/smoke.
  SAMEdbhACTIVE continues boundedusermechanism, no oldreruns/Word/PDF/10%forcing.

## 2026-10-12 H36B true live causal arrival-chain smoke qualification

- Registered separately at14:39:17.746971UTC after15runtime/independentfeature/
  clockfixturesPASS. New36100/300s oneCPUworker, not merelysource mockreplay.
  No H35datafit, source/window/gates or original agent/world/trainer modification.
- Actual600ticks/30native20tick rewardwindows/12complete80s overlappingcohorts,
  initialcar distance>200m. Full80s nativeFT program plans frozenbeforefuture;
  independentlyrebuilt andeachactualframe matched.0RL/fit/optimizer/bufferupdates.
- 1485currentinitialcar records:1041observedarrival/444censorednonarrival,
  styles537/374/574. Censored80 isnottrueETA80, repeatedcohortsnotindependentn.
  Zero recordedcollision/teleport/route/type/phase errors;420negative localnative
  delay retained,118completed/636unfinished. No training/prediction/controlgain.
- Independent1291365rawchecksPASS/0FAIL;5996crossreceiptaccountingPASS/0FAIL.
  Controllercompleted14:39:59.771345UTC. Single smokeconsumed,36100retired.
  Nextactualfullfitcollection/interface notimplemented/registered,train36101/02,
  calibration36103/heldout36201/02 stillUNRUN/notauthorized. SAMEdbh willimplement,
  testandfreezeactualnextprotocol thenexecute ifgates/resource/quota permit.
  H35FAILremains0labelgain, notrewrittenasgeneralbehaviorphysicsrefutation.

## 2026-10-12 H36C actual full prediction pipeline started

- Newfullprotocol/settings BEFORE data,source18fixturesPASS, including actualsix
  HGBsourcefits/treeforward,28dim/80s ratherthanH35hardcoded26/10, missinglabel
  exactphysicalpredictionfallback, uniqueoutcome-independent rowSHAselection,
  selected-fit-cellcoverage, pairedpercentages/falsearrivalunits and failurestop.
- Registered15:09:44.573954UTC, fresh36101/02train and36103calib each1800s;
  allthree qualificationBEFOREoncefit;SHAfreezeBEFOREactual36201/02heldouts.
  Mainmodelcapacity/features/windows/gates unchanged,onlycurrent_phase coverage
  metadata added (NOTmodelinput). No olddatafit or originalcore/frozenfileedits.
- Full5run18000ticks,max2CPUworkers actuallystarted. At initializationcontroller
  325/children419/420 live,WSL17752MiBavailable/swap0,short31%/weekly76%shared
  quota. Fit/gain/heldout/controlstillunestablished; sourcefixturefitnottraffic.
- Separatefullstreamingauditor andactualtree/metricreviewer registered. Healthy
  batchonlylightmonitor; no duplicatebigreview/launch/retuning or newarchitecture.

## 2026-10-12 H36C complete scoped negative prediction result and bounded stop

- Full5fresh1800sruns completed,18000ticks/435cohorts/208013rows,107517arrival/
  100496censored. Everyrawclock/currentfeature/knownplan/permutation/nativephase/
  route/type/SchemeA/signedmetric/label/hash gatePASS;98560710rawchecks/0FAIL,
  0collision/teleport,1680negative localdelay kept,allunfinishedcounts retained.
- Oncefit6heads on83236train/41579calib BEFOREactualheldout36201/36202. Allthree
  arms equal MAE7.1021400163/7.0089083141s restricted80s targets; Brier0.0816236991/
  0.0796750232; pairedgains0/0%,mean0,originalpredictionFAIL. No RL/control test.
- Independentreview2150PASS/0FAIL;smallclosure102PASS/0FAIL. ActualBH/permutation
  stylebins[2,2,2]threshold.5 each,physicalzero-inputbins[1,1,1],allactualstyle
  splits0. Thuslabelinputenteredfitting; no incrementinregisteredHGBscope.
  Physicalkinematicforecastvalue/behaviorphysics notgenerallyrefuted orcontrolled.
- Source-scaledONEsupplementclosed,heldoutsretired. No independently evidenced
  newboundedcandidate, so SAMEdbhPAUSED toolconfirmed,notresource/quota blocked.
  Nativecore/frozenH35/H36inputs andallnegativeartifacts unchanged. Broadhuman
  mechanism remainscontrolUNTESTED; do nottrain PPO orblindlyaddmodules fromFAIL.

## 2026-10-13 H37 source-supported individual response exclusion

- Humancontinue retains individual-response->timing->efficiency mechanism. New
  AI hypothesis uses current configured acceleration to conservatively exclude
  reachability before the next10s decision, not refit categorical HGB/old data.
- Pinned SUMO1.19 maxNextSpeed supports driver acceleration/type-max ceiling;
  prospective fresh live audit must verify it. SpeedFactor is sampled per car,
  but desired AllowedSpeed is NOT assumed strict; both logged, not in bound.
- Source10fixtures/428independent checks PASS, runtime8fixtures PASS. Native
  192incoming lanes equal-length per edge, min304.82m >262.5m guarded new-entry
  bound. Edge-union cohorts avoid assuming current intent is future realizedturn.
- Separate smoke37100/300s/600ticks/max1worker protocol implemented before
  traffic. No changed actions/fit/RL; false individual certificate or any native
  safety/source bound violation stops qualification. New full37101/02 currently
  unrun/notauthorized. Passing smoke is not efficiency evidence.

- H37B independently qualified fresh37100:600ticks/30windows/2012339checks
  PASS/0FAIL;0collision/teleport/bound/route/type/phase errors. Eligible368
  node-windows, physical117/individual121/permutation119 certificates,
  individualadditional4 on3nodes vspermutation2; allfalse0. Actual per-car
  speedFactor differs within each vType, logged ONLY, no cap claim or model fit.
  331negative local delay retained,121completed/634unfinished. No controlgain.
- After smoke, separately registered fresh37101/02 each1800s unchangedONE
  full-shadow candidate, max1CPUworker/7200ticks/0fit. Eachseed>=10 additional
  correct individualcertificates on>=4nodes and beatpermutation; independent
  qualification and zero false remain necessary. No rescoring/tuning old data.

## 2026-10-13 H37 completed qualification but insufficient decision leverage

- Twofullfresh1800sruns complete:7200ticks/360windows; each2160eligible node
  windows. Raw qualification37257911/37141558checksPASS/0FAIL;0collision/
  teleport/route/type/phase/actualaccel-bound errors, allinitialcrossing coverage
  qualified, physical/individual/perm falsecertificates all0.
- Individualextra4/4 on4/3nodes vspermutation5/4. Eachregistered >=10count and
  strictlybeatperm gatefails; secondalso<4nodes. Each4/2160=.185185% is only
  window incidence, NOTqueue/delay/green time saving. Controller00:10:35.583954
  UTC FAIL_REGISTERED_ACTION_LEVERAGE_GATE retained, no tuned threshold/seeds.
- Smallindependentresultaccounting1495PASS/0FAIL rebuilds allwindow denominator,
  actualprotectedcrossing/extra/count/node/oldSHA/FAILdecision, withoutbigraw
  audit rerun. Source18fixtures pass, originalcore/frozeninputs unchanged.
- Bothfullnegative localdelay275/354 and unfinished1590/1581 retained;actual
  completed3352/3361. No behavior-driven signalactions or fit/RLupdates, no
  controlbenefit ordual10%. Accurateone-sided excludes do not establishETA or
  actionvalue; source bound is tooloose here for enoughspecificincrement.
- Close ONEH37supplement,37100/01/02retiredfromtuning. Broadhumanmechanism not
  generallyrefuted. No new evidencedregisteredcandidate; sameautomation pause
  required, no expansion, extra data or deploymentfrom thisFAIL. Fullreport
  outputs/behavior_signal_summary/dbh_h37/h37_temporal_exclusion_summary_report.md.
