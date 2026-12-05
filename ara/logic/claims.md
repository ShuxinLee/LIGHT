# Claims

## C01: Action-wise behavior-conditioned forecasts improve control
- Statement: H18 adds predictive value over matched traffic-only/shuffled controls
  on common held-out transitions, and this improves paired final-test control metrics.
- Status: weakened
- Provenance: ai-suggested
- Falsification criteria: no incremental predictive value, or no control advantage
  against either matched control, or failure of frozen traffic-metric guardrails.
- Proof: H18 common-heldout v1 numerical gate failed (C04); control benefit remains untested. A serious physical-validity warning (C05) limits generalization of this negative result.
- Dependencies: a frozen common held-out evaluation and final-test analyzer.
- Tags: H18, hypothesis, controlled-synthetic, not-publication-ready

## C02: H18 prototype wiring passes the bounded implementation tests
- Statement: Four seed-351 1ep/300-step SUMO smoke runs completed; the selected
  DBH unittest suite passes 224 cases, including 26 H18 cases.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: a nonreproducible test, invalid artifact, input mismatch,
  or defect in the checked runtime boundary invalidates the affected scope.
- Proof: evidence/README.md, referenced smoke audit and original logs.
- Dependencies: only the current implementation/configuration and test scope.
- Tags: implementation-only, not-efficacy

## C03: Final-test correction removes the old real_observed queue advantage
- Statement: Repaired real_observed paired mean queue improvement for DBH-DRL(PPO)
  vs PPO is -0.101014%; aggressive is +0.363447%, not a ten-percent result.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: wrong source identity, invalid endpoint parsing or paired
  calculation would invalidate this numerical interpretation.
- Proof: ../../outputs/behavior_signal_summary/final_test_endpoint_repair/v1/.
- Dependencies: logged final precision; three OTHER synthetic execution duplicates
  remain explicitly qualified; this does not certify checkpoint or manuscript provenance.
- Tags: correction, negative-evidence, source-preserved

## C04: H18 does not pass the registered incremental prediction gate
- Statement: Six complete traces and nine four-epoch fits give aligned-vs-count
  paired MSE gain +0.600989% (3/3), below the registered 1%; aligned-vs-shuffled
  is -0.805412% (0/3). The frozen numerical gate is FAIL.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: incorrect inputs, seed averaging or checkpoint replay
  would invalidate this numerical claim; independent replay currently reproduces it.
- Proof: ../../outputs/behavior_signal_summary/dbh_redesign_h18_predictive_gate/v1/decision.json
  and independent_verification.json in the same directory.
- Dependencies: exact four-epoch budget, controlled synthetic random-phase data;
  C05 limits physical interpretation. Persistence gain is NOT control gain.
- Tags: negative-evidence, n3-heldout, no-test-tuning, no-control-training

## C05: Physical safety is not certified despite computational checks passing
- Statement: All six trajectories accumulate 5033-5208 vehicle teleport starts
  and 10066-10414 collision-related vehicle involvements. Existing pseudo_step
  directly switches green phases after the initial timer without prep_phase;
  three noninitial switch cases reproduce this on the unchanged method.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: wrong telemetry semantics or nonreproducing method
  characterization would invalidate the affected observation.
- Proof: ../../outputs/behavior_signal_summary/dbh_redesign_h18_predictive_gate/v1/execution_summary_cn.md
  and signal_execution_safety_audit.json in the same directory.
- Dependencies: sums are not unique vehicles or independent crashes; causation
  of all collision counts by the phase defect alone is NOT established. Cache
  phase matching does not certify a complete engine light-state timeline.
- Tags: physical-validity, safety, prior-source-unchanged, hypothesis-pivot

## C06: H25 prefix-service fails its registered prediction gate
- Statement: On fresh neutral-acting seeds1611/1612,the prefix model service MAE
  is0.748238425649 vs neutral0.680803126371,worse9.90525699%;queue MAE also worse.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Incorrect paired labels,eligibility,arithmetic or input
  drift would invalidate this scoped numerical finding.
- Proof: ../../outputs/behavior_signal_summary/dbh_h25/prediction_v1/prediction_gate_decision.json
  and independent_audit.json;postrun_label_audit.json verifies supplementary checks.
- Dependencies: Controlled-synthetic setting,n2 prediction seeds,H22 fixed profile
  medians,neutral acting policy and next10s labels. No control efficacy was tested.
- Tags: negative-evidence, no-test-tuning, scoped-not-universal

## C07: H25 engineering correctness does not establish behavioral control value
- Statement: Twenty-nine tests and2/2 smoke runs pass;neutral-limit rollout error0,
  independent halting-count difference0. Candidate control was not authorized
  because C06 failed,even though its implementation and coverage checks passed.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: A reproduced engineering mismatch or invalid registration
  would invalidate the affected scope;neither an efficacy nor optimality claim.
- Proof: ../../outputs/behavior_signal_summary/dbh_h25/engineering_smoke_report.md
  and h25_summary_report.md,with all raw registrations/logs retained.
- Dependencies: Only the frozen H25 parameterization and bounded tested conditions.
- Tags: implementation-only, not-final-control, preserved-negative-outcome

## C08: H26 headway information does not pass the registered service-count gate
- Statement: Fresh holdout1633/1634 gives per-style vs pooled eventheadway MAE
  gain7.5599915%,but servedcount MAE gain1.6045978%,below frozen5%. Coverage and
  engineering gates pass;independent798 arithmetic/raw/hash checks reproduce FAIL.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Incorrect registration,calibration split,labels,fit or
  paired arithmetic would invalidate this scoped finding.
- Proof: ../../outputs/behavior_signal_summary/dbh_h26/collection_v1/applicability_decision.json
  and independent_audit.json in the same directory.
- Dependencies: Two synthetic-oracle neutral-acting heldout trajectories,
  current0.5s environment,range-limited observations,one-pass median tables.
  No behavioral control or training benefit was tested.
- Tags: negative-transfer, no-holdout-tuning, not-universal

## C09: H26 startup observations do not identify fluid-model startup loss
- Statement: 6012/6042 calibration and5979/6002 heldout eligible startup values
  lie at0.5s resolution. Observer is pre-command;phase is applied inside World.step.
  First observed continuous-green crossing latency differs semantically from
  the startup term subtracted from the fluid predictor's available service time.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Reproducing a different clock order,distribution or
  model parameter definition would require revising the affected assertion.
- Proof: ../../outputs/behavior_signal_summary/dbh_h26/collection_v1/postrun_measurement_audit.json,
  World.step source and prefix_behavior_network_control.py rollout.
- Dependencies: This limits interpretation;it does not prove the sole causal
  explanation of C08 or exclude all driving-behavior control value.
- Tags: measurement-scope, identifiability, no-posthoc-repair

## C10: Source clock and fluid parameter semantics differ from measured first latency
- Statement: Actual strict executor fixture applies newgreen at3.0s while the
  pre-command observer first records it at3.5s. The actual unrestricted prefix
  rollout integrates C(T)=max(0,T-ell)/h,firstwholevehicle mass atell+h,notell.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Unchanged source executor/rollout fails to reproduce
  the stated fixtures,or later physical trace demonstrates a different scope.
- Proof: ../../outputs/behavior_signal_summary/dbh_h27/source_semantics_audit_recovery1.json.
- Dependencies: Deterministic source fixtures,not actual SUMO discharge outcomes;
  H27 fresh measurement subsequently completed under C11/C12. This source claim does not establish control improvement
  or the sole cause of H26 prediction failure.
- Tags: code-characterization, not-simulator-efficacy

## C11: H27 actual phase-application clocks identify a one-tick observer lag
- Statement: Fresh neutral-only seeds1641/1642 retain5985frontmost firstdischarges;
  median actual first latency1.0s for eachstyle in eachseed,oldobserverlag0.5s.
  Smoke1640 and both1800s measurements PASS engineering;32tests and independent
  5781039raw/leader/crossing/sequence arithmetic checksPASS. No fitted parameters.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Reconstructed actual-clock order,initial front identity,
  crossing matching,seed split,source hashes or summary arithmetic do not agree.
- Proof: ../../outputs/behavior_signal_summary/dbh_h27/h27_service_clock_identifiability_report.md
  and collection_v1/independent_analysis_audit.json.
- Dependencies: Synthetic existing mixed traffic,neutral unchanged controller,
  all16 nodes,0.5s ticks;medians are descriptive,not causal style effects.
- Tags: actual-clock, first-leader, no-fit, not-control-efficacy

## C12: H27 does not identify three homogeneous-style service intercepts
- Statement: 322initial-prefix sixcrossing sequences exist,but homogeneous style
  counts5/0/2 fail frozen>=10perstyle. DecisionINSUFFICIENT_SERVICE_INTERCEPT_IDENTIFICATION.
  Keep100negative rankintercepts of966;do not clip,fit or installstartupcoefficients.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Reproducing different eligible sequence membership,
  counts,registered thresholds or arithmetic changes this coverage decision.
- Proof: ../../outputs/behavior_signal_summary/dbh_h27/collection_v1/analysis/summary.json
  and green_episodes.csv in the same analysis directory.
- Dependencies: Frozen H27 rank/window/queue rule and two registered measurement
  seeds;insufficient identification is not a demonstration of no behavior effect.
- Tags: coverage-failure, no-seed-scan, no-startup-transfer

## C13: H28 common-startup style-headway count hypothesis failed its fresh test
- Statement: A shared first latency with three follower-style headways might
  predict initially queued discharges better than shared latency/oneheadway.
- Status: refuted
- Provenance: ai-suggested
- Falsification criteria: Fresh1673/1674 heldout count-MAEgain<5%,nonpositive gain
  on eitherseed,overprediction-frequency penalty>2pp or failedcoverage/safety.
- Proof: ../../experiments/h28-shared-startup-prefix-count/protocol_v1.md;
  ../../outputs/behavior_signal_summary/dbh_h28/holdout_v1/gate/decision.json
  and gate/independent_audit.json: count-MAE gain-3.083392%,bothseedsworse.
- Dependencies: Fresh1671/1672 onepass calibration and prospective heldout gate,
  not H27fitdata,pure-style saturation calibration or a livecontroller change.
- Tags: preregistered, minimal-parameters, refuted-in-registered-scope

## C14: H28 style follower headways worsened heldout initial-prefix count prediction
- Statement: Sharedtau1.0s and pooledh2.0s versus styleh2.0/2.0/1.5s, fittedonce
  onfresh1671/1672, yield heldout MAE0.653687586 versus0.673843335 on2183windows.
  Both1673/1674 deteriorate(-3.813559%/-2.364395%);44changedpredictions allworse.
  Coverage/safety/hash gates and independent raw11677663/causal276542checksPASS.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Independent rawlabels,fitmedians,seed separation,
  registration hashes or paired MAE arithmetic disagree with preserved records.
- Proof: ../../outputs/behavior_signal_summary/dbh_h28/h28_summary_report.md;
  h28_completion_manifest.json,holdout_v1/gate/decision.json,
  holdout_v1/gate/independent_audit.json,prediction_change_by_seed.csv.
- Dependencies: C13;fixed16-node neutral shadow controller,onecontrolledscenario,
  twoheldoutseeds,initial stopped queue,nextknown10s boundary,dt0.5s. Not a claim
  of no physicalbehavior effect or trafficcontrol gain. No finaldual10%success.
- Tags: negative-transfer, no-posthoc-tuning, independent-audit, bounded-stop

## C15: H29 movement-competitive Q prototype passes its software fixtures
- Statement: Nineteen tests verify four-action layout correspondence, sixteen-node
  Q shape, equal2222-parameter arms, identical initial Q, optional feature-gradient
  isolation, missing behavior, phase/movement permutations, padding and one
  finite synthetic optimizer update.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Rerunning the documented suite fails these invariants,
  or inspecting the architecture gives different capacities/initialization.
- Proof: ../../tests/test_h29_movement_competition.py;
  ../../experiments/h29-movement-competitive-ddqn/implementation_check_v1.md.
- Dependencies: Synthetic software fixtures only;not an actual SUMO mapping,
  PFRL DoubleDQN update, reward equality, safety or traffic control result.
- Tags: architecture-only, not-control-efficacy

## C16: H29 optional conditional motion information may improve phase values
- Statement: A small movement-to-phase Double-DQN with conditional style-motion
  statistics might improve control beyond an identically structured pooled-motion
  baseline, without relying on a fixed service-rate table.
- Status: refuted
- Provenance: ai-suggested
- Falsification criteria: The separately frozen paired control gate fails against
  the matched neutral arm, violates safety/guardrails, or lacks lawful observable
  label attribution. Architecture tests do not count as passing this claim.
- Proof: ../../experiments/h29-movement-competitive-ddqn/design_v1.md;
  H29C/H29D verify engineering only. The separately registered H29E 50ep screen
  is now closed; see ../../outputs/behavior_signal_summary/dbh_h29/h29e_closure_report.md.
- Dependencies: Correct native action map, common unchanged reward, causal motion
  inputs, label coverage, identical parameter/budget arms and fresh independent seeds.
  Native twenty-tick temporal reward parity passed the scoped H29D preflight;
  current style inputs remain privileged controlled synthetic labels.
- Tags: new-bounded-hypothesis, no-success-guarantee, human-authorized-pivot
- Resolution 2026-10-05, provenance ai-executed: Refuted only for the registered
  H29E candidate and necessary gates, not all possible behavior-aware methods.
  Both observed BH queue increments are negative; even a positive missing third
  endpoint could not yield the required two of three positive queue increments.
  Both Q arms also fail the unchanged zero-teleport condition. BH test1923 is
  missing after an engineering failure; no three-seed mean or final gate is imputed.

## C17: H29B physical-lane attribution fails its frozen availability gate
- Statement: Original seed1810 runs failed before a replay update. Recovery1
  completed both arms with27 updates but exact physical-lane attribution was
  78.4712776%/81.7567568%, below the registered95% gate. All7652 disagreement
  snapshots refer to same-edge native intended movements, not cross-edge demand.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Independent preserved raw lane/link records, native
  topology, coverage denominators or frozen95% threshold disagree with this audit.
- Proof: ../../outputs/behavior_signal_summary/dbh_h29/runtime_smoke_v1_recovery1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h29/attribution_semantics_v1.json.
- Dependencies: Seed1810 engineering data only; recovery sources and failed logs
  preserved. Observable intention is not future executed lane ground truth.
- Tags: engineering-failure, no-retrospective-gate-change, raw-evidence-retained

## C18: H29C intended-movement Double-DQN passes a scoped real update smoke
- Statement: Prospectively registered fresh1811 executes both2222-parameter arms
  over300s train plus300s evaluation at16 nodes. Each has480 transitions and27
  actual optimizer updates; all209 independent checks pass. Evaluation has zero
  updates; identical initial tensors/Q/states, native four actions, phase clocks,
  route/type guards, causal feature arithmetic and safety are verified.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Reconstructing raw feature/reward/time/phase records,
  source hashes, initial-state equality, training steps or safety counters fails
  a registered engineering check.
- Proof: ../../outputs/behavior_signal_summary/dbh_h29/intended_movement_smoke_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h29/runtime_integration_summary.md.
- Dependencies: C15,C17;current first-TLS intention and synthetic vType labels
  are privileged controlled inputs, not field behavior observations. Pointwise
  reward equality only. No fair baseline comparison or final dual10% evidence.
- Tags: real-update-smoke, independent-audit, synthetic-input-scope, not-control-efficacy

## C19: H29C endpoint rewards are not temporally equivalent to native PPO rewards
- Statement: Native PPO trainer averages twenty per-tick rewards per decision;
  H29B/C smoke instead used the endpoint reward. A new strict interval accumulator
  passes four software fixtures, but live temporal parity remains unverified.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Native source or independent interval reconstruction
  demonstrates identical aggregation, or the strict accumulator fixtures fail.
- Proof: ../../trainer/tsc_trainer.py;
  ../../tests/test_h29_temporal_reward.py;
  ../../experiments/h29-movement-competitive-ddqn/protocol_matched_baseline_harness_v1.md.
- Dependencies: C18;H29D fresh1812 five-arm preflight must freeze actual config
  and hashes after baseline fixtures. Native PPO rollout1024 is not reduced.
  H29B/C checkpoints are not promoted into comparative performance screening.
- Tags: temporal-fairness, preflight-pending, no-smoke-performance-selection

## C20: H29D native baseline and temporal reward preflight passes its raw audit
- Statement: Five fresh1812 native-baseline/Q executions complete with416
  independent checksPASS. SchemeA per-tick reward and20tick-mean target errors0;
  metric reconstruction<=2.78e-16, route/type/phase/safety errors0. Native1024
  source-only PPO fixture performs64steps per actor/critic; real300s PPO preflight
  has30samples/node and0updates as expected. No smoke metric ranking is used.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Source/config/library hashes, raw clock/phase/reward/
  metric reconstruction or native actual optimizer fixture disagree with records.
- Proof: ../../outputs/behavior_signal_summary/dbh_h29/matched_baseline_harness_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h29/h29d_preflight_summary.md.
- Dependencies: C19; original agent/world/trainer/net/route/vTypes unchanged.
  Real300s preflight and software PPO update are engineering, not control efficacy.
- Tags: native-baseline-parity, temporal-fairness, scoped-independent-audit

## C21: H29E matched backbone and behavior screen is frozen and underway
- Statement: Fifteen unique registered runs use train1821-23/test1921-23, native
  PPO and matched2222-parameter APC/BH,50x1800s plus one independent endpoint;
  two stateless baselines each run one test per seed. All49testsPASS7.042s,
  112source/config/input and2library hashes frozen before launch. Backbone2%
  and behavior-increment1% paired gains, seed/safety/TT/throughput gates fixed.
- Status: revised
- Provenance: ai-executed
- Falsification criteria: A frozen input changes, a seed is dropped or retuned,
  independent raw audit fails, or the candidate misses any registered gain/safety
  or guardrail condition. Interim learning metrics cannot support promotion.
- Proof: ../../experiments/h29-movement-competitive-ddqn/protocol_bounded_screen_v1.md;
  ../../outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h29/h29e_monitor_latest.md.
- Dependencies: C16,C20. At launch no endpoint existed. Early retained training teleports in
  PPO/APC are adverse safety evidence; do not equate running code with eligibility.
  Full conditional-control benefit, independent dual10% and optimality unestablished.
- Tags: prospectively-frozen, matched-ablation, safety-evidence-retained, no-success-claim
- Resolution 2026-10-05, provenance ai-executed: Historical launch record is
  retained above. The batch ended14COMPLETED/oneFAILED, noneRUNNING/PENDING.
  Original audit1251PASS/four expected completenessFAIL remains engineeringFAIL;
  partial51PASS and secondary7461PASS verify preserved records, not eligibility.
  No confirmation or formal run is authorized. Existing dbh automation is PAUSED.

## C22: H29E closure separates verified arithmetic from failed control gates
- Statement: Complete and partial H29E records preserve frozen inputs and support
  a bounded negative decision: APC has paired queue gain11.889489% but delay
  deterioration10.662194% relative to the only all-three safety-qualified external
  arm, neutral N-MPC. Both Q arms fail safety; BH has two adverse queue increments
  and a missing third endpoint. Neither independent formal dual10% nor behavior
  increment is established.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Independent frozen-hash, endpoint, seed accounting,
  safety counts, paired percentage arithmetic or missing-slot reconstruction
  disagrees with preserved records. This statement does not assert global inferiority.
- Proof: ../../outputs/behavior_signal_summary/dbh_h29/h29e_closure_report.md;
  ../../outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/failure_review_v1/partial_raw_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/failure_review_v1/closure_verification_v1.json.
- Dependencies: C16,C20,C21;50ep screening, fixed16-node controlled synthetic
  scenario, actual stopped queue and dimensionless speed-loss delay. The failed
  partial contains37full episodes plus one10s decision inepisode38, not a final
  test. All failures and seeds are retained; safety and engineering are distinct.
- Tags: independently-verified-negative-evidence, incomplete-batch, bounded-stop,
  no-posthoc-gate-change, no-final-acceptance

## C23: Paired response modeling with reference fallback is a new bounded hypothesis
- Statement: A small common signed action-response predictor and optional style
  residual may identify joint phase changes that improve actual stopped queue
  and dimensionless delay relative to neutral N-MPC without worsening native
  cost. Unsupported or estimated adverse joint candidates retain the reference.
- Status: revised
- Provenance: ai-suggested
- Falsification criteria: Fresh registered paired prediction, action-value or
  control gates fail; exact causal replay cannot be restored; the style residual
  fails its matched no-style and same-capacity permutation comparisons.
- Proof: pending traffic validation;
  ../../experiments/h30-reference-pareto-dynamics/design_v1.md;
  ../../experiments/h30-reference-pareto-dynamics/validation_plan_v2.md.
- Dependencies: C22;H29 remains closed. H30 is model-based, not a complete DRL
  controller. Empirical residual envelopes are not physical safety certificates.
  Thirty-nine common coefficients plus eighteen optional coefficients do not
  give equal effective statistical capacity merely by allocating equal slots.
- Tags: prospective-redesign, joint-response, reference-abstention, not-control-evidence
- Resolution 2026-10-06, provenance ai-executed: H30B fresh seed30100 failed
  exact causal replay and necessary safety before any predictor fit. The
  registered label-collection mechanism is closed and existing dbh is paused.
  The conditional behavior-control hypothesis remains empirically untested,
  not refuted by this engineering failure; no unpaired replacement is authorized.
  See C25 and ../../outputs/behavior_signal_summary/dbh_h30/h30b_closure_report.md.

## C24: H30 source-only prototype passes bounded software and preservation checks
- Statement: H30A passes44 new software fixtures and77 selected regression
  fixtures, with sixteen new registered artifact hashes and112 protected
  historical artifact hashes plus two library hashes unchanged. Missing labels
  exactly recover the common prediction. No simulator or policy training ran.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Fixture output, coefficient equality, missing-label
  fallback, joint selection algebra or registered hash reconstruction disagrees
  with the preserved source-only records.
- Proof: ../../outputs/behavior_signal_summary/dbh_h30/architecture_v1/decision.json;
  ../../outputs/behavior_signal_summary/dbh_h30/architecture_v1/software_tests.log;
  ../../outputs/behavior_signal_summary/dbh_h30/h30a_architecture_report.md.
- Dependencies: C23;software correctness does not establish learned prediction,
  physical safety, live topology mapping, control improvement or dual10%.
  Pre-data validation v2 adds joint intervention cardinalities1/2/4/8/16 and
  requires context support; the original plan and its frozen hash remain intact.
- Tags: source-only, scoped-engineering-evidence, no-traffic-result, preserved-failures

## C25: Fresh H30B replay fails engineering while preserved negative evidence verifies
- Statement: Seed30100 uninterrupted source completes300s without recorded
  collision/teleport/route-type errors, but restored reference branches diverge
  and replay_a at36.0s reports colliding vehicleIDs2.0/2.2 and teleport-start2.2.
  Only732/1800ticks and36/90intervals exist. Original audit retains598failures
  including538tick-pair component mismatches; secondary read-only3247checks
  confirm the original arithmetic, failures, protected inputs and output hashes.
  No predictor efficacy or control gain was evaluated.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Independent reconstruction of original raw clocks,
  source safety, branch vehicle-ID events, replay differences, native rewards,
  completeness or frozen hashes disagrees. A secondary PASS cannot override
  original ENGINEERING_INCOMPLETE or establish a behavioral benefit.
- Proof: ../../outputs/behavior_signal_summary/dbh_h30/h30b_closure_report.md;
  ../../outputs/behavior_signal_summary/dbh_h30/identity_replay_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h30/identity_replay_v1/failure_closure_v1/closure_verification.json;
  ../../outputs/behavior_signal_summary/dbh_h30/identity_replay_v1/failure_closure_v1/software_tests.log.
- Dependencies: C23,C24; the current paired collection mechanism is unusable.
  Internal serialization cause UNKNOWN; no style-effect/global-inferiority
  inference. Existing dbh PAUSED under the prospective stop rule; H30C and
  later stages unrun and unauthorized. Full original and partial evidence kept.
- Tags: bounded-engineering-stop, independently-verified-negative-evidence,
  no-efficacy-claim, no-unpaired-substitute, preserved-failures

## C26: Reference-initialized constrained policy learning is a new bounded hypothesis
- Statement: Fresh uninterrupted reference imitation and a constrained
  variational actor update with separate unchanged-reward/queue/delay critics
  may improve both control metrics without the old Q or snapshot dependency;
  a small style branch must additionally beat neutral and label-permutation.
- Status: hypothesis
- Provenance: ai-suggested
- Falsification criteria: Live causal/native-reward engineering, action-return
  support, student imitation safety, paired screen, fresh confirmation or formal
  gates fail; BH fails either matched neutral or same-capacity permutation.
- Proof: learned-control efficacy pending; ../../experiments/h31-reference-constrained-variational/design_v1.md;
  ../../experiments/h31-reference-constrained-variational/validation_plan_v1.md.
- Dependencies: C22,C25; old candidates remain closed. 432 nominal parameters do
  not equal effective capacity, and estimated marginal costs are not physical
  sixteen-node safety certificates. At H31A no teacher, traffic fit or live
  controller existed; subsequent reference-only engineering is scoped by C28.
  The registered H31B3 fresh-reference prerequisite later fails as C30 records;
  no learned-policy efficacy test or safe-teacher fit is inferred from it.
- Tags: human-authorized-redesign, untested-control-hypothesis, small-style-head,
  unchanged-reward, separate-cost-constraints, no-snapshot-oracle

## C27: H31 final bounded source prototype passes while earlier failures are retained
- Statement: Current recovery2 prototype passes all50 source-only assertions
  and345 independent checks, including the original8 numeric examples and exact
  duplicate-state expansion, with216 protected checks and source/library hashes
  unchanged. Original review231/1 and recovery1 test46/47 plus review284/2 remain
  intact. At H31A no H31 traffic or policy training was executed; C28 records
  the later fresh reference-only probe separately, not learner efficacy.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Preserved test accounting, numerical primal/KL/dual
  reconstruction, exact-tying equivalence, model/optimizer rollback or frozen
  source/library hashes disagree with the stored software records.
- Proof: ../../outputs/behavior_signal_summary/dbh_h31/h31a_redesign_report.md;
  ../../outputs/behavior_signal_summary/dbh_h31/numerical_recovery2/decision.json;
  ../../outputs/behavior_signal_summary/dbh_h31/numerical_recovery2_review/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h31/architecture_review_v1/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h31/numerical_recovery1/software_tests.log.
- Dependencies: C26; original entropy solver correctly abstained at premature
  convergence. An inactive-KL LP certificate and EXACT identical-estimate ties
  fix software limitations without cost/KL/gap relaxation or new seeds. This
  does not establish traffic critic reliability, imitation safety, control gain,
  behavioral increment, independent dual10% or global optimality.
- Tags: scoped-source-evidence, versioned-local-repair, preserved-negative-records,
  no-traffic-result, no-physical-safety-certificate

## C28: Fresh H31 reference features and native metric arithmetic are reconstructed
- Statement: Seed31100 reference-only300s/600ticks/30decisions/all16 probe
  has174216 independent raw checks PASS/0FAIL, unchanged native routes/types/
  reward/actions and zero recorded safety violations. Current firstTLS intent
  coverage1.0; model weights frozen,updates0.590 local signed delay observations
  are negative and must not be clipped to accommodate a nonnegative critic.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Raw clocks/features/queue/delay/reward/phase/route/type,
  model hashes or exact audit accounting disagree with recorded measurements.
- Proof: ../../outputs/behavior_signal_summary/dbh_h31/current_feature_probe_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h31/current_feature_probe_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h31/h31b1_current_feature_report.md.
- Dependencies: C26,C27. This verifies one reference-only engineering probe,
  not a real learned critic, student safety, behavioral increment or dual10%.
  Synthetic vTypes remain privileged inputs and intent is not a future label.
- Tags: reference-only-engineering, signed-native-metric, fixed-route, no-learning

## C29: Signed native return interface is software-compatible after preserved local failures
- Statement: Same432-slot signed-delay/positive-queue model and exact sampled
  cost/bound translation pass SAME30 assertions, original72 regressions and170
  independent direct-primal/return-target/fullmodel/nonemptyoptimizer checks.
  Original27/30+3dtype errors and import-before-fixture MKL failure are retained.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Original-unit costs/bounds, translation equivalence,
  native expected-policy targets, nonempty rollback, preserved failure logs,
  numeric constraints or hashes disagree with independently rebuilt records.
- Proof: ../../outputs/behavior_signal_summary/dbh_h31/signed_returns_import_recovery2/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h31/signed_returns_import_recovery2/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h31/signed_returns_v1/software_tests.log;
  ../../outputs/behavior_signal_summary/dbh_h31/signed_returns_recovery1/software_tests.log;
  ../../outputs/behavior_signal_summary/dbh_h31/h31b2_signed_return_report.md.
- Dependencies: C28; repairs affect scalar dtype and subprocess import order
  only, not precision/gates/seeds/model selection. Real action-return support,
  teacher imitation/student safety and control improvement remain unestablished.
- Tags: scoped-software-evidence, signed-cost-algebra, retained-engineering-failures,
  not-critic-support, not-physical-safety, not-control-efficacy

## C30: Both fresh H31B3 references fail the frozen necessary teleport gate
- Statement: Registered teacher31101/31102 stop on their first native teleport
  at1719.5s/1653s,3439/3306ticks. Both have zero collision/route-type errors and
  no learning update. Original streaming audits7524779/7149964PASS and exactly
  five expected incomplete/budget/safety failures each; separately registered
  tail/receipt arithmetic review1980PASS/0FAIL confirms failure, not gatePASS.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Original/source/sync hashes, stopping vehicle/time,
  raw safety events, partial/tick/action accounting, native last-interval
  arithmetic or retained failure names disagree with independent receipts.
- Proof: ../../outputs/behavior_signal_summary/dbh_h31/teacher_collection_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h31/teacher_collection_v1/s31101/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h31/teacher_collection_v1/s31102/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h31/teacher_collection_v1/failure_review_v1/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h31/h31b3_teacher_negative_evidence_report.md.
- Dependencies: C26,C28,C29.116software fixtures and487protected PASS do not
  certify reference safety. Actual6745ticks; no teacherfit/scales/budget/
  checkpoint/student/comparison/heldout/formal. Generic engineering FAIL is
  substantively a reference necessary safety failure, not proven resource
  outage. Teleport cause unknown; untrained H31 effectiveness not tested.
  Closed registered teacher/warmstart direction, SAMEdbh PAUSED under bounded
  stop; no blind seed/anchor replacement, gate relaxation or final10% assertion.
- Tags: preserved-all-seeds, reference-safety-failure, independent-negative-evidence,
  no-learner-fit, no-efficacy-claim, bounded-stop

## C31: Direct two-cost PPO updates plus an informed training critic may improve control
- Statement: The newly proposed PA-PPO may improve both stopped queue and
  signed approximate delay against the strongest safe same-total-budget
  comparator; BH-PA-PPO may provide additional benefit over matched neutral
  and same-capacity current-vehicle-label permutation through its value critic.
- Status: untested
- Provenance: ai-suggested
- Falsification criteria: Separately frozen real-runtime/safety gate fails;
  final20percent update abstention/rejection exceeds80percent; paired control
  screen/unchanged confirmation or independent formal fails its registered
  two-cost, incremental, safety, travel/throughput or cross-seed criteria.
- Proof: ../../experiments/h32-pareto-asymmetric-ppo/design_v1.md;
  ../../experiments/h32-pareto-asymmetric-ppo/validation_plan_v1.md.
- Dependencies: C30 motivates avoiding an unqualified reference teacher; it
  does not prove H32 effectiveness. Native environment reward is unchanged
  but policy-learning objective explicitly changes in neutral and BH equally.
  Actor is behavior-blind at deployment; no online behavioral action claim.
  Synthetic types remain privileged controlled labels; prediction is not
  control evidence. Global optimality or guaranteed10percent is not asserted.
- Tags: falsifiable-new-hypothesis, training-only-behavior, two-cost-learning,
  no-reference-teacher, no-control-result

## C32: H32A source-only common-gradient and transaction primitives pass scoped checks
- Statement: Preregistered H32A passes39fixtures and1033 independently rebuilt
  GAE/grid/model/transaction/hash checks with280protected sources/inputs/libraries
  unchanged. Sixteen independent four-phase actor/critic models have596656
  nominal slots/arm and initial matched outputs. Actual synthetic Adam step
  acceptance and rejection with fullmodel/both nonemptyoptimizer rollback work.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Frozen hashes, explicit GAE sums, independent grid
  min-norm arithmetic, initial/common/missing model parity, actual displacement,
  sampled losses/KL or complete model/optimizer rollback disagree with receipts.
- Proof: ../../outputs/behavior_signal_summary/dbh_h32/architecture_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h32/architecture_v1/software_result.json;
  ../../outputs/behavior_signal_summary/dbh_h32/architecture_v1/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h32/h32a_redesign_report.md.
- Dependencies: C31 remains UNTESTED. Zero simulation ticks/traffic updates;
  fixture observation dimension12 is not a verified live dimension. Matching
  nominal slots is not matching effective capacity. Same-batch guards are not
  physical safety or proof of control gain, and do not authorize traffic.
- Tags: source-only-evidence, actual-adam-rollback, signed-gae, not-physical-safety,
  not-control-effectiveness

## C33: H32B1 on-policy and native update interfaces pass scoped source checks
- Statement: SAME69 assertions and2277 independently rebuilt source checks pass
  after retained SUMO import failure and66PASS/3fixture errors. Bounded recovery
  changes fixture generation only;306protected hashes remain unchanged. Source
  1024rows, four1024-row shuffles and64global attempts/commits are independently
  counted; native PPO1024/64/4epoch optimization takes64steps/parameter.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Frozen sources, source targets, exact endpoint cache,
  segmented terminal/truncation GAE, native optimizer paths, all16 transaction
  receipts, retained failures or independently counted attempts disagree.
- Proof: ../../outputs/behavior_signal_summary/dbh_h32/rollout_fixture_recovery2/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h32/rollout_fixture_recovery2/source_fixture_diagnostic.json;
  ../../outputs/behavior_signal_summary/dbh_h32/h32b_interface_progress_report.md.
- Dependencies: C31 remains UNTESTED. Source rows are not traffic samples.
  External native boundary wrapper discloses reset/truncation correction;
  original agent/world/trainer are unchanged. Episode counts do not establish
  equal total optimization compute or control-effectiveness evidence.
- Tags: source-only-update-evidence, preserved-fixture-failures, exact-endpoint-cache,
  native-budget-preserved, no-control-gain

## C34: Fresh H32B2 evaluation verifies native mapping and shared metric arithmetic
- Statement: Preregistered fresh32101/300s evaluation has600ticks,30decisions,
  31frames and174341independent checksPASS/0FAIL after9configuration tests.
  Actual physical observation dimension16 at every node yields38315nominal
  parameters/node and613040/all16. Collision,teleport,phase-clock androute/type
  errors are zero on this observed path. Training updates and buffer size are0.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Actual registration/synchronization hashes, native
  observation ordering, four-phase mapping, current labels/intention, raw
  float32 SchemeA/20tick targets, stopped node SUM, signed lane-road-node delay,
  safety records or frozen evaluation weights disagree with independent raw data.
- Proof: ../../outputs/behavior_signal_summary/dbh_h32/native_probe_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h32/native_probe_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h32/native_probe_v1/controller_result.json;
  ../../outputs/behavior_signal_summary/dbh_h32/h32b_interface_progress_report.md.
- Dependencies: C31 remains UNTESTED; C32 parameter counts refer to dimension12
  fixtures only.10510included observations are not distinct vehicles.470negative
  local delay values and660unfinished trips retained. Synthetic vTypes are
  privileged controlled input; firstTLS intentions are not future executed turns.
  Zero errors in a short untrained greedy probe do not certify learned-policy
  safety, critic informativeness, behavior increment, final dual10% or optimality.
- Tags: native-evaluation-interface, actual-observation-dimension, signed-metric-audit,
  preserved-censoring, not-training-or-control-efficacy

## C35: H32B3 versioned recording software passes without learner or gate changes
- Statement: The original19/21PASS,1ERROR,1FAIL source result remains preserved.
  Bounded versioned independent scalar carry reset and legal queue fixture
  correction yields SAME21assertions plus1witness22PASS and616independent
  target/transaction/nonempty rollback checksPASS/0FAIL. Learner/model/guards
  and original frozen files are unchanged.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Frozen model/source/assertion hashes change, corrected
  scalar carry disagrees with explicit forward targets, or complete optimizer
  transaction/rollback receipts disagree with independent reconstruction.
- Proof: ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_source_v1/software_result.json;
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_source_recovery1/software_result.json;
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_source_recovery1/independent_review.json.
- Dependencies: C31 remains UNTESTED. Software optimizer steps do not establish
  real traffic updates, learned safety, control gain or behavior value.
- Tags: source-recording-recovery, retained-failure, no-learning-gate-change

## C36: H32B3 actual initialization fails its native safety gate before learning
- Statement: Registered fresh32102 native/PA/BH/permutation runs all fail on
  vehicle1.89 teleport at1033s, each2066ticks/103complete action vectors and0
  optimizer updates. Original3363070PASS/20necessary-gateFAIL retained; bounded
  negative receipt review2802PASS/0FAIL verifies hash/count/tail arithmetic and
 1477current unfinished vehicles/arm. Same automationdbhPAUSED is tool-confirmed.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Raw safety/clock/action prefixes, frozen hashes,
  optimizer receipts, exact five failed gates/arm or current unfinished IDs
  disagree with the preserved raw and independent negative-review records.
- Proof: ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_recovery1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_recovery1/controller_result.json;
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_recovery1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_recovery1/negative_receipt_review_v1/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h32/h32b3_negative_evidence_stop_report.md.
- Dependencies: C31 remains UNTESTED, not refuted by a preupdate trajectory.
  This closes the registered initialization gate only; no trained-policy
  ineffectiveness or absence of behavior effects is established. Completed
  trips/TT partial summaries are unavailable, not0. Root teleport cause unknown.
  No screen/confirmation/formal or seed replacement/rerun is authorized.
- Tags: actual-initialization-safety-failure, negative-evidence, no-optimizer-update,
  not-control-efficacy-refutation, preserved-censoring, bounded-stop

## C37: H33 service-deficit support and current label urgency may enable qualified control
- Statement: A common actual-service/receiving support governor may allow
  native PPO to explore without registered initialization safety failures;
  conditional current stopped-label urgency may add benefit over identical
  physical/service inputs and same-capacity label permutation. Both hypotheses
  require fresh live data; they are not claimed from H32's untrained failure.
- Status: weakened
- Provenance: ai-suggested
- Falsification criteria: Fresh registered live necessary safety/coverage/
  infeasibility gate fails, or qualified paired control screen fails external
  queue/delay2percent and behavior increment1percent over neutral/permutation,
  seed-direction, cost or authority gates. Preupdate failure closes that
  implementation gate, not a universal learned-policy/behavior refutation.
- Proof: Original hypothesis/design retained at
  ../../experiments/h33-service-deficit-ppo/design_v1.md and validation_plan_v1.md.
  Fresh H33B2 registered initialization failed its necessary feasibility gate;
  see C40. The prerequisite is falsified for this v1 implementation, while
  trained-policy and incremental behavior benefits remain untested, not refuted.
- Dependencies: C36 is historical motivation only; teleport cause UNKNOWN.
  C38 supports software equations, not live causal features, physical safety
  or final dual10percent. Governor gains and behavior increments are separate.
- Tags: new-human-redesign, masked-native-ppo, current-label-urgency,
  no-service-table-or-oracle, control-untested

## C38: H33 source equations and static mappings pass their frozen checks
- Statement: Pre-test frozen H33A33fixtures and1674independent probability/
  entropy/clipping/gradient/support/static/hash checks PASS/0FAIL. Common
  initial neutral/BH/permutation outputs match;42629nominal parameters/node,
  682064all16.90protected+9source+2library entry-file hashes unchanged. Static
 16TLS has192connections,64without uppercase-G protection. No traffic run.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Frozen source/input hash, independent equation,
  common initialization, parameter-count or static phase/movement mapping
  receipts disagree with preserved outputs. Hashing two entry files does
  not assert a whole dependency environment certificate.
- Proof: ../../outputs/behavior_signal_summary/dbh_h33/architecture_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h33/architecture_v1/source_summary.json;
  ../../outputs/behavior_signal_summary/dbh_h33/architecture_v1/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h33/architecture_v1/static_phase_mapping.json;
  ../../outputs/behavior_signal_summary/dbh_h33/h33a_redesign_report.md.
- Dependencies: C37 initialization prerequisite later fails in C40; learned
  control/behavior remain untested. Static support is not live coverage or
  joint physical safety; nominal equality is not equal effective capacity.
  Missing label0 means no label contribution for common fixed weights, not
  equality of independently trained policies. Every permissive-only queue
  remains in metrics; necessary conflicts stop, never fail open.
- Tags: source-only, explicit-independent-equations, static-permissive-limit,
  no-traffic-no-control-effect, fixed-core-inputs

## C39: H33 causal source and available live-prefix arithmetic pass frozen checks
- Statement: H33B1 sixteen source fixtures and889explicit independent checks
  PASS/0FAIL. Separately registered H33B2 eight configuration/formula fixtures
  PASS before live33101. The available910s/1820tick prefix has4592actualvia
  discharge events,0direct fallback/unknown intent/discharge disagreements;
  explicit streaming reconstruction16298456scalar checksPASS/0FAIL retains
  signed delay, native SchemeA, real queue, phase clocks and frozen hashes.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Raw clock/movement/events/clocks/features/reward,
  actual native phase/route/type or frozen input/output receipts contradict
  the independent checks, or the partial prefix is presented as1800s complete.
- Proof: ../../outputs/behavior_signal_summary/dbh_h33/causal_source_v1/source_result.json;
  ../../outputs/behavior_signal_summary/dbh_h33/causal_source_v1/independent_review.json;
  ../../outputs/behavior_signal_summary/dbh_h33/full_horizon_gate_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h33/full_horizon_gate_v1/independent_audit.json.
- Dependencies: C38 source equations remain historical software evidence.
  C40 governs necessary initialization FAIL. Scalar audit checks are not
  independent statistical observations, physical safety or control efficacy.
  Labels are synthetic privileged inputs and firstTLS is intent, not future turn.
- Tags: causal-prefix-arithmetic, source-pass-not-method-pass, no-control-gain

## C40: H33 protected-only overdue rule fails the registered native-action feasibility gate
- Statement: Fresh33101 untrained neutral governor stops at910s onJ7:9.
  Queue8/no-discharge136.5s exceeds120s; last actual reset773.5s, native four
  characterss/s/s/s and no protectedG. Oldest overdue is not skipped. Frozen
  result is FAIL_NECESSARY_INITIALIZATION_GATE with0updates;259post-completion
  checksPASS/0FAIL verify the failed movement/counts/hashes and retained1451
  unfinished vehicles/941completed trips. SAMEdbh PAUSED tool-confirmed.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Original native phases, raw current clock/status,
  FIFO oldest-overdue selection, actual preserved rows/updates or completion
  receipts disagree with the registered rule and independent closure review.
- Proof: ../../outputs/behavior_signal_summary/dbh_h33/full_horizon_gate_v1/runtime_receipts/result.json;
  ../../outputs/behavior_signal_summary/dbh_h33/full_horizon_gate_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h33/full_horizon_gate_v1/post_completion_review_v1.json;
  ../../outputs/behavior_signal_summary/dbh_h33/h33b_negative_evidence_stop_report.md.
- Dependencies: C37 prerequisite weakened, not general behavior refuted.
  Native permissive service is legally possible: no uppercaseG is not proof
  no vehicle can cross. Zero partial collision/teleport does not pass full1800s
  gate. No initialized policy was trained and BH/permutation were only shadows.
  No repeat33101, threshold/phase modification,33102update/screen/formal or
  unsupported architecture successor is authorized from this failed v1 gate.
- Tags: native-permissive-domain-mismatch, registered-infeasibility,
  zero-updates-not-behavior-refutation, preserved-negative-evidence, bounded-stop

## C41: H34 source-correct native direct-signal mapping and support arithmetic pass
- Statement: 20 H34 fixtures and2293independent sumolib/request-index/support
  checksPASS/0FAIL;192native connections split128direct and64four-phase-invariant
  stop-before-permissive links,0unsupported. Original H33 remains closed.
  Invariant queues/clock/features/metrics/events are retained with explicit alarms;
  new masks do not purport to guarantee all-movement actual service.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Independent junction/TLS index/request-bit mapping or
  immutable phase character/action domain disagrees with production map; queued
  invariants are hidden; source tests are presented as traffic/safety evidence.
- Proof: ../../outputs/behavior_signal_summary/dbh_h34/source_domain_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h34/source_domain_v1/source_result.json;
  ../../outputs/behavior_signal_summary/dbh_h34/source_domain_v1/independent_review.json;
  ../../experiments/h34-native-actuation-domain/protocol_source_v1.md.
- Dependencies: C40 is a prior failed guarantee, not rescored. `s` is legally
  permissive, not red; fixed permission does not exclude shared-lane/receiving
  indirect interactions. New domain rule is AI-suggested, not user-confirmed.
- Tags: native-actuation-domain, independent-source-only, invariant-metrics-retained

## C42: H34 fails necessary untrained physical safety despite correct available-prefix arithmetic
- Statement: Fresh34101all16 intended1800s gate stops1658.5s on native teleport
  12.102;3317raw/3316encoded/165fullintervals and0updates. Frozen arithmetic/hash
  39530917scalar checksPASS/0FAIL, closure312PASS/0FAIL preserve the necessaryFAIL,
  2299completed/1969unfinished and all17receipt hashes. SAMEdbh remainsPAUSED.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Preserved raw/native warnings/phase clock or frozen
  receipts contradict the actual teleport, partial counts or unchanged models;
  the failed prefix is presented as complete1800s or trained behavior refutation.
- Proof: ../../outputs/behavior_signal_summary/dbh_h34/full_horizon_gate_v1/registration.json;
  ../../outputs/behavior_signal_summary/dbh_h34/full_horizon_gate_v1/independent_audit.json;
  ../../outputs/behavior_signal_summary/dbh_h34/full_horizon_gate_v1/closure_crosscheck.json;
  ../../outputs/behavior_signal_summary/dbh_h34/h34b_negative_evidence_stop_report.md.
- Dependencies: C41 mapping PASS is not physical safety. Final window shows
  J16green3age245s/J16:5red, while the last domain mask selected urgentJ16:8;
  complete yield causality and efficacy of an alternative fair scheduler unknown.
  BH/permutation were only equal zero-init shadows, not learned comparators.
  No behavior/control gain or dual10% established; no retry or training authorized.
- Tags: necessary-initialization-teleport-failure, no-policy-refutation,
  arithmetic-not-safety, preserved-censoring, bounded-stop

## C43: H35 does not establish short-window categorical-label prediction increment
- Statement: Once-frozen18models on fresh current200m/10s rows yield BH-versus-
  physical heldout release-cohort countMAE gains0/0% on35221/35222; neither beats
  same-capacitycurrentlabelpermutation. Arrival/release estimates identical;
  BHstartup-time slightlyworse. Labels actually reach the feature blocks, but
  fiveheads use0style splits; startup-time uses6. Registered predictiongateFAIL.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Preserved actual treeforward/features/rowSHA/modelSHA/
  paired metrics or fit-before-heldout logs disagree with independent review.
- Proof: ../../outputs/behavior_signal_summary/dbh_h35/prediction_fixedtime_v1/;
  ../../outputs/behavior_signal_summary/dbh_h35/prediction_fixedtime_v1/outcome_review_default_recovery1/;
  ../../outputs/behavior_signal_summary/dbh_h35/h35_prediction_summary_report.md.
- Dependencies: Human individual-timing mechanism remains broader/untested for
  control. Original0tick typedfailure andMPteleports are collectionqualification
  failures, not prediction refutations. ONE nativeFixedTime measurement alternative
  is not strongestbaseline or efficiencycredit. n=2seeds/repeatedvehicles only.
  Original reviewer metadataFAIL preserved; correctiondidnotchange fittedmodels.
- Tags: scoped-negative-evidence, labels-present, rich-physical-comparator,
  prediction-not-control, heldout-retired

## C44: H36 known-plan and initial-current-road arrival telemetry pass a bounded live smoke
- Statement: Source geometry192incominglanes median982.475m/free70.73254s yields
  prospective80s horizon.10source and15runtimefixturesPASS; new36100 live600ticks/
  12cohorts yield1485rows/1041arrivals/444censored. All knownplan source/current
  clocks/realizedframes/native20tick rewards/route/type/currentlabel/permutation/
  labels reconstruct:1291365raw+5996closurechecksPASS/0FAIL.0updates andzero recorded
  collision/teleport/phase errors; fullfit/control notexecuted.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Initialcurrent scope/knownplan source contains future
  traffic, actualframe arithmetic or censoredlabel identities contradict receipts,
  counts/hashes differ, or consumed smoke is presented as fullpredictionbenefit.
- Proof: ../../outputs/behavior_signal_summary/dbh_h36/source_v1/;
  ../../outputs/behavior_signal_summary/dbh_h36/live_smoke_v1/;
  ../../outputs/behavior_signal_summary/dbh_h36/h36_live_smoke_report.md.
- Dependencies: C43 kept negative; H36 source scale is AI-suggested independent
  prospective supplement, not a user-selected80s parameter or oldholdout retune.
  CategoricalvType labels privilegedcontrolled, notrealdriver identification;
  repeated/overlappingcohorts notindependentn. No prediction/control/dual10%proof.
- Tags: causal-known-plan, live-smoke-only, restricted-arrival-censoring,
  source-supported-scale, predictive-increment-pending

## C45: Individual behavior timing information can improve signal efficiency
- Statement: Predict individualarrival/start/release from currently observable
  driving behavior and motion, then choose signal timing to reduce wasted green
  and unnecessary stopping. This is the human research mechanism, not a claim
  that a stylelabel determines exact ETA or guarantees efficiency improvement.
- Status: untested
- Provenance: user
- Falsification criteria: Properly registered fresh predictive and supported-
  action/control comparisons fail incremental accuracy and road-efficiency gates
  against matched physical/permutation and strongestSAFEfairbudget baselines.
- Proof: Pending controlled effect validation; C43 scopednegative/C44engineering
  qualification alone do not settle the broader mechanism.
- Dependencies: Current trajectory and uncertainty/censoring essential; behavior
  must be individualobservation not fabricated from grid class proportions.
- Tags: user-mechanism, behavior-to-arrival-to-signal, control-effect-untested

## C46: Completed H36 prediction data and explicit label-input checks retain zero increment
- Statement: Fivefresh1800s measurements allqualified,18000ticks/208013initial
  records/107517arrivals/100496censored,98560710rawchecksPASS/0FAIL. Sixheads
  oncefit on83236train/41579calib beforeactualheldouts. Allthreearms identical
  restrictedarrivalMAE7.1021400163/7.0089083141s,pairedgain0/0%.2150independent
  actualtree/selection/calib/metricchecks and102closurechecksPASS. Actualstyle
  inputbinsbinary butallhead style splits0. SAMEdbhPAUSED after boundedFAIL.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Preserved profileSHA/inputbin lineage/explicittree
  forward/calibration/selectedcoverage/rawclock/labels/pairedgate/chronology or
  unfinished/native-safety records disagree with independentactualreceipts.
- Proof: ../../outputs/behavior_signal_summary/dbh_h36/prediction_v1/;
  ../../outputs/behavior_signal_summary/dbh_h36/h36_prediction_summary_report.md;
  ../../outputs/behavior_signal_summary/dbh_h36/h36_negative_evidence_stop_report.md.
- Dependencies: C44smoke onlyprerequisite, C43shortscope remainsnegative; C45
  humancontrolmechanism stillUNTESTED.2newheldoutstochasticseeds/repeatedfixed
  IDs/types/routes andoverlap notdriver/networkgeneralization. Physicalkinematic
  relevance notrefuted. Restricted80 notuncensoredETA/trafficdelayseconds.
- Tags: completed-confirmatory-prediction, categorical-label-no-increment,
  inputs-present, negative-evidence-retained, bounded-pause-not-quota

## C47: H36 optional label achieves its prospective conditional predictive increment
- Statement: In the registered fullroad>200m/80s FixedTime collection scope,
  optionalstyle improvesmatchedphysical restrictedarrivalMAE pairedmean>=5%
  across36201/02, bothpositive andbothbeat samecapacitylabelpermutation, with
  Brier/falsearrival/coverage/safety gates unchanged.
- Status: refuted
- Provenance: ai-suggested
- Falsification criteria: Anyfrozen necessarygate fails onqualifiedfreshheldouts;
  actualgains0/0%,mean0, neitherbeatsplacebo despiteallnecessaryengineeringPASS.
- Proof: ../../experiments/h36-source-scaled-long-arrival/protocol_source_v1.md;
  ../../experiments/h36-source-scaled-long-arrival/protocol_prediction_v1.md;
  ../../outputs/behavior_signal_summary/dbh_h36/prediction_v1/prediction_decision.json;
  ../../outputs/behavior_signal_summary/dbh_h36/prediction_v1/closure_accounting_v1/result.json.
- Dependencies: OnlythisregisteredHGB/config/source/candidate refuted, notall
  behaviorphysics/forecasting/controlmethods. No heldoutrefit/safetygatechange,
  controltraining/dual10%/globaloptimality inferenceauthorized. Currentoldformals
  remainunread andheldout36201/02 nowretired.
- Tags: scoped-hypothesis-refuted, once-fit-before-heldout, no-blind-successor

## C48: Current acceleration envelope is qualified but gives little incremental green-window information
- Statement: H37 source18fixtures/428sourcechecks and allthree fresh shadow
  runs qualify7800ticks with zero physical/individual false protected-discharge
  certificates and native safety/source-bound failures. Fulltwo seeds each2160
  eligiblewindows yield individualadditional4/4 on4/3nodes vspermutation5/4.
  Raw74399469fullchecks and1495smallclosurechecks PASS/0FAIL. No changedsignal
  actions, fit/RLupdates orcontrolbenefit established.
- Status: supported
- Provenance: ai-executed
- Falsification criteria: Frozenactualgetters/sourceceilings/permutation/clock/
  edge-cohort/crossing/reward/metric/route/type/SHA/summary arithmetic contradict
  preservedreceipts oranotherqualified fullgate result was omitted.
- Proof: ../../outputs/behavior_signal_summary/dbh_h37/live_smoke_v1/;
  ../../outputs/behavior_signal_summary/dbh_h37/validation_v1/;
  ../../outputs/behavior_signal_summary/dbh_h37/result_accounting_v1/result.json.
- Dependencies: C45 broaderhumanmechanism remainsUNTESTED. Currentgetters are
  privilegedcontrolledinput, not realdriverobservability. One-sided exclusion
  notexactETA/switchsafety/green-timesaving; observed.185185%incidence not
  queue/delay effect. Desiredspeed getters loggedonly, not strictcap assumption.
- Tags: causal-current-response, reachability-not-eta, all16-shadow,
  scoped-negative-increment, engineering-pass-not-control-pass

## C49: H37 individual acceleration bound has prospective decision leverage beyond physical and permutation
- Statement: Each freshfull37101/02 individually has >=10additionalcorrect
  protected-no-discharge certificates on>=4nodes and strictlybeat samefunction
  currentprofilepermutation, with unchangedzero-false/native-safety qualification.
- Status: refuted
- Provenance: ai-suggested
- Falsification criteria: Anyregisterednecessary gate fails; actualadditional
  4/4 vsperm5/4 failscounts and strictincrement, secondalsoonly3nodes.
- Proof: ../../experiments/h37-individual-response-exclusion/protocol_source_v1.md;
  ../../experiments/h37-individual-response-exclusion/protocol_validation_v1.md;
  ../../outputs/behavior_signal_summary/dbh_h37/validation_v1/controller_result.json;
  ../../outputs/behavior_signal_summary/dbh_h37/h37_temporal_exclusion_summary_report.md.
- Dependencies: C48rawqualification cannotrescueleveragetest. ONEcandidate
  closed/37100/01/02retired; nooldheldoutfit ornewblindcontrollerfromFAIL.
  Notglobaldriverphysics refutation, no independentformaldual10% claim.
- Tags: preregistered-gate-fail, no-seed-removal, bounded-scientific-stop
