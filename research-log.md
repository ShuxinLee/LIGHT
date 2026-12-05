# DBH-DRL Algorithm Redesign Research Log

## 2026-08-28: Bootstrap and frozen protocol

- The user requested a redesign with an aspirational improvement near 10%.
- The target is treated as a hypothesis, not a number to manufacture.
- Existing 7F results show the strongest reproduced PPO-family queue result at
  approximately 8.63 vehicles, with DBH-DRL(PPO) only about 0.69% better on queue.
- Existing demand sensitivity favors PPO overall; behavior sensitivity supports
  only conditional benefits.
- The current PPO observation contains incoming lane counts but omits explicit
  waiting counts and current phase information.
- Existing behavior state contains four values only. Uniform fallback records are
  observationally indistinguishable from genuinely balanced high-entropy records.
- Existing per-scenario behavior sensitivity trains a separate policy in each
  mostly static composition, so constant behavior context provides little
  within-run adaptation signal.
- Frozen screening seeds are 51/52/53. Frozen confirmation seeds are 61/62/63.
- All routes, actions, metrics, and old outputs remain unchanged.

## 2026-08-28: V2 implementation tests and smoke

- Added three falsifiable representation candidates around an unchanged PPO
  objective, unchanged `scheme_a` reward, unchanged signal-phase action, and the
  original fixed Changsha routes.
- `PPO-ATS` adds normalized lane counts, waiting counts, queue ratios, current
  phase one-hot state, and normalized phase duration.
- `DBH-FiLM-PPO` adds an observed/fallback indicator and trip-count reliability;
  high behavior entropy is no longer treated as missing or unreliable by itself.
- `DBH-Experts-PPO` mixes zero-initialized Calm/Neutral/Aggressive residual experts
  around the same advanced traffic-state policy.
- Eight representation tests and two merged-config boundary tests passed.
- Smoke protocol: seed 51, 1 episode, 300 train/test steps, libsumo, CUDA,
  `max_parallel=1`.
- Smoke outcome: 4/4 COMPLETED, 0 FAILED. All 16 intersection agents reported
  `device=cuda`; no traceback, killed process, CUDA/OOM, phase, shape, action,
  reward, behavior-data, or route-control error was found.
- Smoke metrics are functionality checks only and are not used for candidate
  ranking. The frozen 50-episode screening on seeds 51/52/53 is now admissible.
- Started the frozen 50-episode screening with 12 runs (4 methods x seeds
  51/52/53), 3600 train/test steps, libsumo, CUDA, and `max_parallel=2`.
- Initial state: `RUNNING=2`, `PENDING=10`, `FAILED=0`. The first two runs are
  reproduced `PPO-LC` baselines for seeds 51 and 52. No parallelism escalation is
  automatic; the batch will be monitored under the predeclared gate.

## 2026-08-28: Screening monitor 1

- Status remains `RUNNING=2`, `PENDING=10`, `COMPLETED=0`, `FAILED=0`.
- PPO-LC seeds 51 and 52 reached episode 2/50; their logged processes match the
  live WSL `run.py` processes.
- No stale status, traceback, killed process, TypeError, CUDA/OOM, phase, shape,
  action, reward, or behavior-data error was found in the active attempts.
- WSL had about 16.5 GB available memory and zero swap use. Each run was CPU-bound
  at approximately one core while GPU utilization remained low, consistent with
  libsumo environment stepping dominating these small PPO networks.
- Parallelism remains frozen at 2; no resource-based or result-based change was made.

## 2026-08-28: Screening monitor 2

- Status: `RUNNING=2`, `PENDING=10`, `COMPLETED=0`, `FAILED=0`.
- PPO-LC seed 51 and seed 52 both reached episode 15/50. Their status PIDs still
  match the two live `run.py` processes, and both logs continue to update.
- The active attempts contain no stale status, traceback, killed process,
  TypeError, CUDA/OOM, phase, observation, action, reward, or behavior-data error.
- WSL available memory was about 15.2 GB with zero swap use; GPU memory was about
  2.0/16.3 GB. Parallelism remains 2 under the frozen protocol.

## 2026-08-28: Screening monitor 3

- Status remains `RUNNING=2`, `PENDING=10`, `COMPLETED=0`, `FAILED=0`.
- PPO-LC seed 51 reached episode 33/50 and seed 52 reached episode 34/50.
- Both PIDs match live processes; logs are current and contain none of the frozen
  harmful-error patterns.
- WSL available memory was about 15.2 GB, swap use remained zero, and GPU memory
  was about 2.8/16.3 GB. Parallelism remains 2.

## 2026-08-28: Screening monitor 4

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=8`, `FAILED=0`.
- PPO-LC seed 51 completed with queue 10.4849, travel time 359.5069, delay
  0.3271, and throughput 8771. Seed 52 completed with queue 13.4590, travel time
  359.9007, delay 0.3313, and throughput 8669.
- The two baseline seeds show substantial queue variability; no candidate decision
  will be made before seed 53 and paired candidate seeds complete.
- PPO-LC seed 53 and PPO-ATS seed 51 are running at episode 2/50. Their PIDs match
  live processes and their active logs contain no harmful-error pattern.
- WSL available memory was about 16.5 GB with zero swap use; parallelism remains 2.

## 2026-08-28: Screening monitor 5

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=8`, `FAILED=0`.
- PPO-LC seed 53 reached episode 14/50; PPO-ATS seed 51 reached episode 19/50.
- Both status PIDs match live processes and active logs contain no harmful-error
  pattern. WSL available memory was about 15.2 GB, swap use was zero, and GPU
  memory was about 3.0/16.3 GB.

## 2026-08-28: Screening monitor 6

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=8`, `FAILED=0`.
- PPO-LC seed 53 reached episode 32/50; PPO-ATS seed 51 reached episode 38/50.
- PIDs and logs remain live with no harmful-error pattern. WSL available memory
  stayed near 15.2 GB, swap use remained zero, and parallelism remains 2.

## 2026-08-28: Screening monitor 7

- Status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=6`, `FAILED=0`.
- PPO-LC seed 53 completed with queue 9.8536, travel time 358.2910, delay
  0.3286, and throughput 8815. The frozen baseline now has all three seeds.
- PPO-ATS seed 51 completed with queue 16.0064, travel time 384.9230, delay
  0.3338, and throughput 8670. This single seed is materially worse than its
  paired PPO-LC seed, but H1 remains undecided until seeds 52 and 53 complete.
- PPO-ATS seeds 52 and 53 are running at episodes 4/50 and 1/50. No harmful-error
  pattern is present, and resource conditions remain stable with zero swap use.

## 2026-08-28: Screening monitor 8

- Status remains `COMPLETED=4`, `RUNNING=2`, `PENDING=6`, `FAILED=0`.
- PPO-ATS seed 52 reached episode 25/50 and seed 53 reached episode 20/50.
- Both active PIDs match the status file; no harmful-error pattern was found.
- WSL available memory was about 15.2 GB, swap use was zero, and GPU memory was
  about 2.1/16.3 GB. Parallelism remains 2.

## 2026-08-28: Screening monitor 9

- Status advanced to `COMPLETED=5`, `RUNNING=2`, `PENDING=5`, `FAILED=0`.
- PPO-ATS seed 52 completed with queue 15.1981, travel time 381.6898, delay
  0.3385, and throughput 8702. Together with seed 51, H1 has failed to beat the
  paired PPO baseline in at least two seeds and therefore cannot pass the frozen
  candidate gate. Seed 53 remains running to preserve the complete negative batch.
- PPO-ATS seed 53 reached episode 47/50. DBH-FiLM-PPO seed 51 has started. No
  harmful-error pattern or resource anomaly was found; swap use remains zero.

## 2026-08-28: H1 batch complete and rejected

- Status advanced to `COMPLETED=6`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- PPO-ATS seed 53 completed with queue 15.8873, travel time 388.1364, delay
  0.3428, and throughput 8723.
- H1 is rejected after all three frozen screening seeds: PPO-ATS queue was worse
  than PPO-LC in every paired seed, while travel time and throughput also degraded.
  This demonstrates that adding queue/phase features in the current normalized
  formulation is not sufficient and should not enter 200-episode confirmation.
- DBH-FiLM-PPO seeds 51 and 52 are now running. Both use CUDA and the original
  Changsha route under the signal-only boundary; no harmful-error pattern is present.

## 2026-08-28: Frozen screening analyzer

- Added a tested blind-analysis script that reads only completed final-test log
  lines, pairs methods to PPO-LC by the frozen seed, and applies the predeclared
  2/3 queue-win and 1% travel/delay/throughput guardrails.
- Four analyzer tests passed, covering metric direction, final-line parsing,
  paired-seed gating, and guardrail rejection.
- The partial audit confirms H1 with 0/3 queue wins, mean queue improvement
  -42.272%, mean travel-time improvement -7.151%, mean delay improvement -2.848%,
  and mean throughput improvement -0.605%. The 10% target was not met.
- Partial analysis is explicitly labeled incomplete and cannot rank H2/H3 before
  their three paired seeds finish.

## 2026-08-28: Preregistered orthogonal follow-up

- Before H2/H3 outcomes were observed, preregistered H5 to separate behavior
  conditioning from the rejected H1 state expansion.
- H5 restores the exact PPO-LC lane-count control state and adds the same
  reliability-aware behavior context through identity-initialized FiLM.
- H5 is triggered only if neither H2 nor H3 passes. It uses unseen screening
  seeds 71/72/73 and unseen confirmation seeds 81/82/83 under the same paired
  metric gate. No active screening code or configuration was changed.

## 2026-08-28: Preregistered H4 parameter sharing

- Trainer audit confirmed that 16 independent agents each maintain their own
  1024-transition PPO rollout while the environment produces 16 local transitions
  per decision. This fragments samples and may explain weak 50/100-episode learning.
- Preregistered H4 before H2/H3 outcomes: Independent PPO-LC, Shared PPO-LC, and
  Shared DBH-FiLM-PPO on unseen screening seeds 91/92/93 and confirmation seeds
  101/102/103.
- The design separates the parameter-sharing gain from the incremental behavior
  gain. A shared baseline improvement cannot be attributed to behavior unless the
  shared FiLM variant also beats the shared baseline by the frozen paired gate.
- Current H2/H3 code, processes, and configs were not changed.

## 2026-08-28: Screening monitor 10

- Status remains `COMPLETED=6`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- DBH-FiLM-PPO seed 51 reached episode 16/50 and seed 52 reached episode 12/50.
- Both processes remain live at their recorded PIDs; active logs contain no
  harmful-error pattern. WSL available memory stayed near 15.2 GB with zero swap.
- No active code/config change or parallelism escalation occurred.

## 2026-08-28: H2 batch complete and rejected

- Status advanced to `COMPLETED=10`, `RUNNING=2`, `PENDING=0`, `FAILED=0` after
  all three DBH-FiLM-PPO seeds and DBH-Experts-PPO seed 51 completed.
- DBH-FiLM-PPO queues for seeds 51/52/53 were 18.5000, 16.8066, and 13.0040,
  compared with PPO-LC queues 10.4849, 13.4590, and 9.8536. The blind analyzer
  recorded 0/3 queue wins, -44.430% mean queue improvement, -5.573% travel-time
  improvement, 0.103% delay improvement, and -1.049% throughput improvement.
- H2 therefore fails both the frozen candidate gate and the guardrails. This is a
  rejection of FiLM combined with the failed advanced traffic state; the
  preregistered H5 remains the clean test of FiLM on the original PPO state.
- DBH-Experts-PPO seeds 52 and 53 remain live at episodes 24/50 and 23/50. Their
  status PIDs match the two `run.py` processes, logs are current, and no harmful
  error pattern is present. WSL available memory is about 15.2 GB, swap use is
  zero, and parallelism remains frozen at 2.

## 2026-08-28: Initial H1-H3 screening complete

- The frozen screening batch completed `12/12` with `FAILED=0`; no `run.py` or
  controller process remained after normal exit.
- DBH-Experts-PPO queues for seeds 51/52/53 were 16.6165, 17.1203, and 13.3236.
  The blind analyzer recorded 0/3 queue wins, -40.300% mean queue improvement,
  -5.952% travel-time improvement, -1.281% delay improvement, and -0.814%
  throughput improvement. H3 fails the candidate gate and guardrails.
- None of PPO-ATS, DBH-FiLM-PPO, or DBH-Experts-PPO passed. All negative runs and
  outputs were retained, with no seed replacement or metric change.
- The preregistered trigger for H5 is satisfied. The next experiment isolates
  reliability-aware FiLM on the exact PPO-LC lane-count state using unseen seeds
  71/72/73; no H1-H3 candidate will enter 200-episode confirmation.

## 2026-08-28: H5 implementation and smoke

- Implemented H5 as an identity-initialized reliability-aware FiLM residual on
  the exact PPO-LC lane-count control path. The PPO clipped objective, reward,
  phase action, fixed OD, and route paths remain unchanged.
- The H5 control layers are copied from a clean PPO-LC initialization, and extra
  behavior-module initialization is isolated from the baseline action-sampling
  RNG stream. Unit tests verify initial output equivalence for different behavior
  contexts and verify trainable FiLM gradients.
- The first candidate smoke attempt exposed an input-width mismatch caused by the
  legacy generator automatically appending four behavior values during base-agent
  construction. This failed attempt was retained. The fix reconstructs the clean
  12-lane PPO control path before attaching the separate six-value behavior context.
- A second bookkeeping failure occurred because the error scanner included the
  retained traceback from the earlier attempt. Error scanning is now scoped to the
  latest H5 attempt and has two regression tests; no log was deleted.
- Final H5 smoke outcome is `COMPLETED=2`, `FAILED=0`. Both PPO-LC and
  DBH-LC-FiLM-PPO completed seed 71 at 1 episode/300 steps. The candidate reported
  all 16 agents on CUDA with traffic_dim=12, behavior_dim=6 and the fixed-route,
  signal-only boundary. H5 is admissible for the frozen 50-episode screen.

## 2026-08-28: H5 frozen screening started

- Started six frozen runs: PPO-LC and DBH-LC-FiLM-PPO on unseen seeds 71/72/73,
  50 episodes, 3600 train/test steps, libsumo, CUDA, and `max_parallel=2`.
- Initial status is `RUNNING=2`, `PENDING=4`, `COMPLETED=0`, `FAILED=0`; PPO-LC
  seeds 71 and 72 are the first active pair. The controller is unique and both
  status PIDs match live `run.py` processes.
- Active logs show the fixed-route, signal-only command boundary and no harmful
  error pattern. WSL had about 16.5 GB available memory, zero swap use, and GPU
  memory about 2.0/16.3 GB. No automatic parallelism escalation is enabled.

## 2026-08-28: H5 screening monitor 1

- Status remains `RUNNING=2`, `PENDING=4`, `COMPLETED=0`, `FAILED=0`.
- PPO-LC seeds 71 and 72 both reached episode 1/50. Their recorded PIDs match the
  two live `run.py` processes and both logs continue to update.
- No traceback, killed process, TypeError, CUDA/OOM, phase, observation, action,
  reward, behavior-data, or route-control error was found.
- WSL available memory was about 16.5 GB, swap use was zero, and GPU memory was
  about 2.0/16.3 GB. Parallelism remains frozen at 2.

## 2026-08-28: H5 screening monitor 2

- Status remains `RUNNING=2`, `PENDING=4`, `COMPLETED=0`, `FAILED=0`.
- PPO-LC seed 71 reached episode 23/50 and seed 72 reached episode 25/50. Both
  status PIDs match live processes and active logs remain current.
- No harmful error pattern or stale process was found. WSL available memory was
  about 15.2 GB, swap use was zero, and GPU memory was about 2.1/16.3 GB.
- Parallelism remains frozen at 2; no candidate inference is made from training
  episode metrics before the final paired test results are available.

## 2026-08-28: H5 screening monitor 3

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`.
- PPO-LC seed 71 completed with queue 10.2722, travel time 360.7649, delay 0.3348,
  and throughput 8800. Seed 72 completed with queue 9.5714, travel time 356.3566,
  delay 0.3246, and throughput 8814. These are the frozen H5 paired baselines.
- PPO-LC seed 73 and DBH-LC-FiLM-PPO seed 71 are running at episodes 4/50 and
  2/50. Their PIDs match live processes and no harmful error pattern is present.
- WSL available memory was about 15.8 GB, swap use was zero, and parallelism
  remains 2. Candidate selection waits for all three paired final tests.

## 2026-08-28: H5 screening monitor 4

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`.
- PPO-LC seed 73 reached episode 26/50; DBH-LC-FiLM-PPO seed 71 reached episode
  19/50. Their PIDs and log modification times remain current.
- No harmful error pattern or stale process was found. WSL available memory was
  about 15.2 GB, swap use was zero, and GPU memory was about 2.1/16.3 GB.
- No code, configuration, route, parallelism, or metric change was made while the
  frozen batch is active.

## 2026-08-28: H5 screening monitor 5

- Status advanced to `COMPLETED=3`, `RUNNING=2`, `PENDING=1`, `FAILED=0`.
- PPO-LC seed 73 completed with queue 10.1335, travel time 359.3050, delay 0.3332,
  and throughput 8810. The unseen H5 baseline is now complete for all three seeds.
- DBH-LC-FiLM-PPO seed 71 reached episode 42/50 and seed 72 reached episode 3/50.
  Both PIDs match live processes and active logs contain no harmful error pattern.
- WSL available memory was about 15.2 GB, swap use was zero, and GPU memory was
  about 2.1/16.3 GB. No partial candidate decision was made.

## 2026-08-28: H5 screening monitor 6

- Status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
- DBH-LC-FiLM-PPO seed 71 completed with queue 9.8168, travel time 358.6600,
  delay 0.3271, and throughput 8816. Its paired PPO-LC queue was 10.2722, so this
  is one favorable paired seed, but it is insufficient for the frozen 2/3 gate.
- Candidate seeds 72 and 73 are running at episodes 22/50 and 8/50. Both PIDs
  match live processes and no harmful error pattern is present.
- WSL available memory was about 15.2 GB, swap use was zero, and parallelism
  remains 2. No selection or tuning decision was made from the single seed.

## 2026-08-28: H5 screening monitor 7

- Status advanced to `COMPLETED=5`, `RUNNING=1`, `PENDING=0`, `FAILED=0`.
- DBH-LC-FiLM-PPO seed 72 completed with queue 9.5530, travel time 356.4491,
  delay 0.3225, and throughput 8818, versus its PPO-LC queue 9.5714. Together
  with seed 71, the candidate currently has two favorable paired queue seeds.
- Seed 73 remains running at episode 32/50 with no harmful error pattern. The
  complete mean guardrails and final frozen decision remain pending seed 73.
- No configuration, route, metric, or seed change was made after observing these
  partial results.

## 2026-08-28: H5 screening complete

- The H5 batch completed `6/6` with `FAILED=0`; all controller and `run.py`
  processes exited normally.
- Candidate queues on seeds 71/72/73 were 9.8168, 9.5530, and 13.4628 versus
  paired PPO-LC queues 10.2722, 9.5714, and 10.1335. This gives 2/3 queue wins.
- The blind analyzer reports mean improvements of -9.410% queue, -0.910% travel
  time, 0.692% delay, and -0.768% throughput. The preregistered screening gate
  passes, but the 10% target is not met and seed 73 exposes material instability.
- H5 advances only to the preregistered 200-episode confirmation seeds 81/82/83.
  Confirmation success will require at least 10% mean queue reduction, 2/3 queue
  wins, and all frozen one-percent guardrails; no threshold is changed post hoc.

## 2026-08-28: H5 independent 200-episode confirmation started

- Completed the pre-run audit and launched six frozen runs: paired PPO-LC and
  DBH-LC-FiLM-PPO on independent seeds 81/82/83, with 200 episodes and 3600
  train/test steps under libsumo and CUDA.
- The confirmation decision rule was encoded and tested before launch: at least
  10% mean queue reduction, at least 2/3 paired queue wins, and no worse than 1%
  mean degradation in travel time, delay, or throughput. The rule will not be
  relaxed after observing results.
- Initial state is `RUNNING=2`, `PENDING=4`, `COMPLETED=0`, `FAILED=0` at
  `max_parallel=2`. PPO-LC seeds 81 and 82 were the first two runs claimed, and
  their status PIDs matched the two live `run.py` processes.
- Initial logs confirmed the fixed Changsha route, signal-phase-only action,
  disabled route guidance/rerouting/dynamic assignment, unchanged Scheme A
  reward, disabled behavior reward, and CUDA configuration. No harmful runtime
  error was present.
- Initial resources were healthy: approximately 16.6 GB WSL memory available,
  zero swap use, and about 1.95/16.3 GB GPU memory in use. Parallelism remains
  fixed at two for the independent confirmation.

## 2026-08-28: H5 confirmation health checkpoint 1

- Status remained `RUNNING=2`, `PENDING=4`, `COMPLETED=0`, `FAILED=0` when the
  first two PPO-LC runs crossed the 10-episode checkpoint.
- PPO-LC seed 81 reached episode 11/200 and seed 82 reached episode 10/200. Both
  status PIDs matched live `run.py` processes, and their logs remained current.
- The retained logs contained no traceback, killed process, TypeError, CUDA/OOM,
  phase-index, observation-shape, action-space, reward-shape, or behavior-data
  error pattern.
- WSL available memory was approximately 15.2 GB, swap use was zero, and GPU
  memory use was approximately 2.05/16.3 GB. Parallelism remains frozen at two.
- No training-episode metric was used for candidate selection, early stopping,
  configuration changes, or confirmation-threshold changes.

## 2026-08-29: H5 confirmation monitor 2

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0` after
  PPO-LC seeds 81 and 82 completed all 200 episodes and their final tests.
- Frozen baseline seed 81 completed with travel time 349.6185, queue 8.3264,
  delay 0.2891, and throughput 8843. Seed 82 completed with travel time
  350.0513, queue 8.4637, delay 0.2916, and throughput 8831.
- PPO-LC seed 83 and DBH-LC-FiLM-PPO seed 81 were claimed next. Their status PIDs
  matched live `run.py` processes, their fixed-route/signal-only settings were
  present in the logs, and no harmful runtime error pattern was found.
- WSL available memory was approximately 16.5 GB, swap use was zero, and GPU
  memory use was approximately 1.93/16.3 GB after the process transition.
- The completed baselines are retained as paired evidence only. No candidate
  decision or threshold change is made before all six confirmation runs finish.

## 2026-08-29: H5 confirmation monitor 3

- Status advanced to `COMPLETED=3`, `RUNNING=2`, `PENDING=1`, `FAILED=0` after
  PPO-LC seed 83 completed all 200 episodes and its final test.
- Frozen baseline seed 83 completed with travel time 349.8778, queue 8.3375,
  delay 0.2887, and throughput 8845. The independent three-seed PPO-LC baseline
  is now complete and retained without seed replacement.
- DBH-LC-FiLM-PPO seed 81 reached episode 157/200, and candidate seed 82 reached
  episode 11/200 after being claimed. Their PIDs matched live processes; all 16
  agent device messages per active candidate confirmed CUDA, and the fixed-route,
  signal-only boundary remained present in both logs.
- No traceback, killed process, TypeError, CUDA/OOM, phase, shape, action, reward,
  or behavior-data error was found. WSL available memory was approximately
  15.2 GB with zero swap, and GPU memory use was approximately 2.03/16.3 GB.
- No paired H5 performance decision is made until candidate seeds 81/82/83 all
  complete and the frozen confirmation analyzer is run.

## 2026-08-29: H5 confirmation monitor 4

- Status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0` after
  DBH-LC-FiLM-PPO seed 81 completed 200 episodes and its final test.
- Candidate seed 81 completed with travel time 349.7000, queue 8.3745, delay
  0.2876, and throughput 8831. This result is retained as one paired observation;
  no early confirmation decision is made from it.
- Candidate seed 82 reached episode 56/200 and seed 83 reached episode 3/200.
  Their status PIDs matched live processes, all 16 agent device messages per run
  confirmed CUDA, and both logs retained the fixed-route, signal-only boundary.
- No harmful error pattern was found. WSL available memory was approximately
  15.2 GB with zero swap, and GPU memory use was approximately 2.04/16.3 GB.
- Confirmation thresholds, seeds, metric directions, and parallelism remain
  unchanged while the final two candidate runs continue.

## 2026-08-29: H5 confirmation monitor 5

- Status advanced to `COMPLETED=5`, `RUNNING=1`, `PENDING=0`, `FAILED=0` after
  DBH-LC-FiLM-PPO seed 82 completed all 200 episodes and its final test.
- Candidate seed 82 completed with travel time 349.9142, queue 8.4118, delay
  0.2920, and throughput 8830. This paired result is retained without changing
  the frozen confirmation rule or drawing an early aggregate conclusion.
- Candidate seed 83 reached episode 166/200. Its status PID matched the live
  `run.py` process, its log remained current, and no harmful runtime error was
  found.
- WSL available memory was approximately 17.1 GB with zero swap, and GPU memory
  use was approximately 1.68/16.3 GB. The final confirmation decision remains
  pending seed 83 and the preregistered analyzer.

## 2026-08-29: H5 independent confirmation complete and rejected

- The H5 confirmation batch completed `6/6` with `FAILED=0`; all controller and
  `run.py` processes exited normally, and the retained logs contained no harmful
  runtime error pattern.
- The preregistered analyzer reports 1/3 paired queue wins and mean improvements
  of -0.118% queue, 0.038% travel time, 0.046% delay, and -0.072% throughput.
  Guardrails pass, but both the 10% mean queue target and 2/3 queue-win rule fail.
- H5 is therefore rejected without seed replacement or threshold relaxation.
  The decision artifacts are retained under
  `outputs/behavior_signal_summary/dbh_redesign_h5_confirmation_200ep/`.
- The next orthogonal hypothesis is preregistered H4 parameter sharing on the
  frozen PPO lane-count state. Its screen remains locked to seeds 91/92/93 and
  its independent confirmation, if earned, to seeds 101/102/103.

## 2026-08-29: H4 implementation and protocol frozen

- Added Shared-PPO-LC with one actor/critic pair shared across intersections and
  separate per-intersection rollout buffers. GAE is computed independently for
  each trajectory before pooled advantage normalization and PPO minibatching.
- The candidate preserves the PPO lane-count observation, clipped objective,
  optimizer hyperparameters, Scheme A reward, signal-phase action, fixed OD, and
  fixed route paths. No behavior reward, route guidance, rerouting, or dynamic
  assignment is enabled.
- Frozen H4 screen seeds are 91/92/93 at 50 episodes; confirmation seeds are
  101/102/103 at 200 episodes if the candidate earns advancement. The screening
  gate and confirmation rule are recorded in
  `experiments/h4-parameter-sharing/protocol.md` before any H4 result exists.
- Shell syntax, Python compilation, config matrices, parameter identity,
  separate-buffer behavior, trajectory-boundary GAE, and prior H5 tests passed
  22/22. H4 is ready for the two-run seed-91 smoke test.

## 2026-08-29: H4 smoke complete

- The sequential H4 smoke batch completed `2/2` with `FAILED=0`: PPO-LC and
  Shared-PPO-LC each completed one 300-step episode and final test on seed 91.
- The candidate log confirmed 16 linked intersections on CUDA, one shared policy,
  pooled rollouts, and per-intersection GAE. Fixed route and signal-only boundary
  messages were present for both methods, with no harmful error pattern.
- The pooled update path also passed a focused unit test using separate synthetic
  trajectories; both buffers were consumed by the leader update without sharing
  buffer identity or crossing GAE boundaries.
- Smoke metrics are compatibility checks only and are not used for H4 selection.
  H4 is ready for the frozen 50-episode screen on seeds 91/92/93.

## 2026-08-29: H4 frozen 50-episode screening started

- Launched the six-run H4 paired screen through the transient systemd user unit
  `dbh-h4-screening.service` at `max_parallel=2`.
- Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`; PPO-LC
  seeds 91 and 92 were claimed first with status PIDs matching live `run.py`
  processes.
- Both initial logs confirm the fixed Changsha route, signal-phase-only action,
  disabled route guidance/rerouting/dynamic assignment, unchanged Scheme A
  reward, and CUDA configuration. No harmful error pattern was found.
- WSL available memory was approximately 18.8 GB, swap use was zero, and GPU
  memory use was approximately 1.29/16.3 GB during startup. Parallelism remains
  frozen at two; no screening decision will use partial results.

## 2026-08-29: H4 startup interruption audited and recovered

- The transient `dbh-h4-screening.service` stopped 24 seconds after launch when
  the WSL invocation ended. Its two child `run.py` processes were terminated
  before either log reached episode 1; the status rows for PPO-LC seeds 91 and
  92 were therefore stale `RUNNING`, not completed or failed experiments.
- Preserved both startup logs and backed up `run_status.csv` under
  `recovery_backup_20260829_062940/`. Only the two dead rows were changed to
  `PENDING_RETRY`; no output, seed, metric, threshold, or configuration was
  removed or replaced.
- Relaunched the frozen six-run screen through a persistent Windows `wsl.exe`
  controller at `max_parallel=2`. PPO-LC seeds 91 and 92 were reclaimed, with
  status PIDs matching the live controller children after launch.
- The recovered logs still confirm fixed route, signal-phase-only action,
  disabled route guidance/rerouting/dynamic assignment, unchanged Scheme A
  reward, and no harmful error pattern. This operational interruption does not
  alter the preregistered H4 decision rule.

## 2026-08-29: H4 screening recovery health checkpoint 1

- The recovered controller remains live at the frozen `max_parallel=2`; status
  is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`, with both status PIDs
  matching live `run.py` processes.
- PPO-LC seed 91 reached episode 21/50 and seed 92 reached episode 18/50. Both
  logs were current, so neither row is stale after recovery.
- No traceback, killed process, TypeError, CUDA/OOM, phase, shape, action, reward,
  or behavior-data error was found. Fixed route and signal-only boundaries remain
  unchanged.
- WSL available memory was approximately 15.2 GB with zero swap, and GPU memory
  use was approximately 2.02/16.3 GB. No partial metric is used for selection or
  configuration changes while the frozen screen continues.

## 2026-08-29: H4 screening health checkpoint 2

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0` after
  PPO-LC seeds 91 and 92 completed all 50 episodes and their final tests.
- Their retained final metrics were, respectively: seed 91 travel time 356.5224,
  queue 9.5394, delay 0.3254, throughput 8821; seed 92 travel time 356.4751,
  queue 9.5460, delay 0.3223, throughput 8824. These are frozen paired baselines,
  not an early H4 decision.
- PPO-LC seed 93 reached episode 2/50, and Shared-PPO-LC seed 91 was claimed next.
  Both status PIDs matched live `run.py` processes; the new shared-policy run was
  still in startup when checked.
- No harmful error pattern or boundary violation was found. Available WSL memory
  was approximately 15.9 GB, swap use was zero, and GPU memory use was about
  1.97/16.3 GB. Parallelism and the preregistered decision rule remain unchanged.

## 2026-08-29: H4 screening health checkpoint 3

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`. PPO-LC
  seed 93 reached episode 25/50 and Shared-PPO-LC seed 91 reached episode 28/50;
  both status PIDs matched live processes and both logs were current.
- No harmful runtime error, stale row, or fixed-route/signal-only boundary
  violation was found. WSL available memory was approximately 15.2 GB with zero
  swap, and GPU memory use was approximately 2.03/16.3 GB.
- Training continues at the frozen parallelism of two. Partial episode metrics
  remain excluded from candidate selection and no protocol field was changed.

## 2026-08-29: H4 screening health checkpoint 4

- Status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0` after
  PPO-LC seed 93 and Shared-PPO-LC seed 91 completed all 50 episodes and final
  tests. Shared-PPO-LC seeds 92 and 93 were then claimed automatically.
- PPO-LC seed 93 retained final travel time 356.3623, queue 9.6375, delay 0.3298,
  and throughput 8813. Shared-PPO-LC seed 91 retained travel time 349.3389,
  queue 8.2865, delay 0.2895, and throughput 8841.
- The seed-91 candidate observation is retained but is not used for an early
  decision. Shared-PPO-LC seeds 92 and 93 reached episodes 10/50 and 5/50; their
  status PIDs matched live processes and their logs were current.
- No harmful error, stale row, or control-boundary violation was found. WSL had
  approximately 15.2 GB available memory, zero swap use, and 2.02/16.3 GB GPU
  memory in use. The frozen screen must complete all three pairs before analysis.

## 2026-08-29: H4 screening health checkpoint 5

- Status remains `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0` while the
  final two Shared-PPO-LC screening runs continue.
- Candidate seeds 92 and 93 reached episodes 44/50 and 35/50. Their status PIDs
  matched live processes, both logs were current, and no stale condition or
  harmful runtime error was present.
- WSL available memory was approximately 15.2 GB with zero swap, and GPU memory
  use was approximately 2.01/16.3 GB. The route, action, reward, parallelism, and
  frozen analysis protocol remain unchanged pending full completion.

## 2026-08-29: H4 screening complete and independent confirmation started

- The H4 screening batch completed `6/6` with `FAILED=0`; no controller or
  `run.py` process remained, and all six logs contained final test metrics with
  no harmful runtime error pattern.
- Shared-PPO-LC won queue on all paired seeds 91/92/93. The frozen analyzer
  reports mean improvements of 12.968% queue, 1.902% travel time, 9.849% delay,
  and 0.253% throughput. The screening gate, guardrails, and aspirational 10%
  queue target pass without changing any threshold after observing results.
- A confirmation pre-run audit verified six unique runs, fixed seeds 101/102/103,
  200 episodes, unique prefixes/logs/outputs, unchanged PPO objective, Scheme A
  reward, signal-phase action, fixed OD/route paths, and disabled guidance,
  rerouting, and dynamic assignment.
- Launched the six-run independent confirmation at `max_parallel=2`. Initial
  status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`; PPO-LC seeds 101
  and 102 were claimed first and their status PIDs matched live processes.
- The final confirmation rule remains at least 10% mean queue reduction, at least
  2/3 paired queue wins, and no worse than 1% mean degradation in travel time,
  delay, or throughput. No partial confirmation result will change the protocol.

## 2026-08-29: H4 confirmation health checkpoint 1

- Initial confirmation status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`,
  `FAILED=0`. PPO-LC seeds 101 and 102 reached episodes 16/200 and 18/200, with
  status PIDs matching live `run.py` processes and current logs.
- No traceback, killed process, TypeError, CUDA/OOM, phase, shape, action, reward,
  or behavior-data error was found. Fixed route and signal-only boundaries remain
  present in both logs.
- WSL available memory was approximately 15.2 GB with zero swap, and GPU memory
  use was approximately 2.02/16.3 GB. Parallelism remains frozen at two and no
  partial metric is used to change the independent confirmation protocol.

## 2026-08-29: H4 confirmation health checkpoint 2

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`. PPO-LC
  seeds 101 and 102 reached episodes 48/200 and 49/200, with matching live PIDs
  and current log timestamps.
- No harmful runtime error, stale row, or fixed-route/signal-only boundary
  violation was found. WSL available memory was approximately 15.2 GB, swap use
  was zero, and GPU memory use was approximately 2.02/16.3 GB.
- Parallelism, seeds, metrics, and the confirmation threshold remain frozen; no
  training-episode value is used for early selection or tuning.

## 2026-08-29: H4 confirmation health checkpoint 3

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`. Both
  PPO-LC seeds 101 and 102 reached episode 83/200, with matching live PIDs and
  current logs.
- No harmful runtime error, stale status, or fixed-route/signal-only boundary
  violation was found. WSL available memory was approximately 15.2 GB, swap use
  was zero, and GPU memory use was approximately 2.03/16.3 GB.
- The independent confirmation continues unchanged at parallelism two; no
  partial training metric affects candidate selection or the frozen rule.

## 2026-08-29: H4 confirmation health checkpoint 4

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`. PPO-LC
  seeds 101 and 102 both reached episode 118/200, with matching live PIDs and
  current log timestamps.
- No harmful error, stale row, or fixed-route/signal-only boundary violation was
  detected. WSL available memory was approximately 15.2 GB with zero swap, and
  GPU memory use was approximately 2.03/16.3 GB.
- The frozen confirmation continues without changing seeds, parallelism,
  evaluation metrics, guardrails, or the primary queue threshold.

## 2026-08-29: H4 confirmation health checkpoint 5

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`. PPO-LC
  seeds 101 and 102 reached episodes 153/200 and 154/200, with matching live
  process IDs and current logs.
- No harmful error, stale status, or control-boundary violation was found during
  the ten-minute observation window. WSL available memory was approximately
  15.2 GB, swap use was zero, and GPU memory use was approximately 2.02/16.3 GB.
- No partial metric, resource state, or elapsed time has changed the frozen
  confirmation design or the independent seed set.

## 2026-08-29: H4 confirmation health checkpoint 6

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`. PPO-LC
  seeds 101 and 102 both reached episode 172/200, with matching live PIDs and
  current logs.
- No harmful runtime error, stale row, or control-boundary violation appeared in
  the ten-minute observation window. WSL available memory was approximately
  15.2 GB, swap use was zero, and GPU memory use was approximately 2.02/16.3 GB.
- The controller remains healthy and will claim the next frozen runs only after
  these baselines complete; no result-dependent scheduling change was made.

## 2026-08-29: H4 confirmation health checkpoint 7

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0` after
  PPO-LC seeds 101 and 102 completed all 200 episodes and final tests.
- Frozen baseline seed 101 retained travel time 349.7127, queue 8.3880, delay
  0.2897, and throughput 8837. Seed 102 retained travel time 349.8032, queue
  8.3714, delay 0.2895, and throughput 8840. These values remain paired baseline
  evidence only; no candidate decision is made before all six runs complete.
- PPO-LC seed 103 and Shared-PPO-LC seed 101 were claimed next and both reached
  episode 2/200. Their status PIDs matched live processes and no duplicate claim
  or harmful error was found.
- WSL available memory was approximately 16.5 GB with zero swap, and GPU memory
  use was approximately 2.03/16.3 GB. The frozen confirmation protocol remains
  unchanged through the task transition.

## 2026-08-29: H4 confirmation health checkpoint 8

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`. PPO-LC
  seed 103 reached episode 14/200 and Shared-PPO-LC seed 101 reached episode
  21/200; their status PIDs matched live processes and both logs were current.
- The Shared-PPO-LC log retained the shared-policy/pooled-rollout marker, while
  both runs retained fixed-route and signal-only boundaries. No harmful error or
  duplicate process was found.
- WSL available memory was approximately 15.2 GB with zero swap, and GPU memory
  use was approximately 2.04/16.3 GB. The observed speed difference is monitored
  only as runtime behavior and does not alter the frozen evaluation protocol.

## 2026-08-29: H4 confirmation health checkpoint 9

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`. PPO-LC
  seed 103 reached episode 27/200 and Shared-PPO-LC seed 101 reached episode
  35/200; both status PIDs matched live processes and both logs remained current.
- The candidate log still contains the shared-policy and pooled-rollout markers.
  No harmful runtime error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found.
- WSL available memory was approximately 15.2 GB with zero swap, and GPU memory
  use was approximately 2.03/16.3 GB. No protocol or scheduling change was made.

## 2026-08-29: H4 confirmation health checkpoint 10

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`. PPO-LC
  seed 103 reached episode 42/200 and Shared-PPO-LC seed 101 reached episode
  52/200, with matching live PIDs and current logs.
- No harmful error, stale status, duplicate process, or fixed-route/signal-only
  boundary violation was found. Available WSL memory was approximately 15.2 GB,
  swap use was zero, and GPU memory use was approximately 2.03/16.3 GB.
- The two runs continue under the unchanged independent confirmation protocol;
  their unequal wall-clock progress is recorded but not used for adaptation.

## 2026-08-29: H4 confirmation health checkpoint 11

- Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`. PPO-LC
  seed 103 reached episode 62/200 and Shared-PPO-LC seed 101 reached episode
  72/200, with matching live PIDs and current logs.
- The twenty-minute observation window contained no harmful runtime error, stale
  status, duplicate process, or fixed-route/signal-only boundary violation.
- Available WSL memory was approximately 15.2 GB with zero swap, and GPU memory
  use was approximately 2.05/16.3 GB. Parallelism and all frozen confirmation
  fields remain unchanged.

## 2026-08-29: H4 independent confirmation completed and analyzed

- The status file reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`, `FAILED=0`.
  No `run.py` or H4 controller process remained. All final logs contained 200
  completed episodes and final test metrics, with zero harmful-error matches.
- PPO-LC final queues on seeds 101/102/103 were 8.3880, 8.3714, and 8.3812.
  Shared-PPO-LC final queues were 8.2528, 8.2345, and 8.3174, producing 3/3
  paired queue wins.
- Blind paired analysis reported mean improvements of 1.336% queue, 0.183%
  travel time, 0.194% delay, and 0.083% throughput. The one-percent guardrails
  passed, but the frozen 10% mean queue target failed. H4 is not confirmed under
  the preregistered success rule; the modest paired benefit is retained without
  relabeling it as target attainment.
- The analysis artifacts are in
  `outputs/behavior_signal_summary/dbh_redesign_h4_confirmation_200ep/`, including
  `summary_by_seed.csv`, `summary_mean_std.csv`, `paired_improvement.csv`, and
  `confirmation_decision.md`.
- No seed, metric, route, action, reward, or threshold was changed after results.

## 2026-08-29: H6 selected for pre-run audit

- The next falsifiable hypothesis is behavior-conditioned parameter sharing:
  `Shared-DBH-FiLM-PPO` versus the stronger `Shared-PPO-LC` baseline.
- The protocol is frozen in
  `experiments/h6-behavior-conditioned-parameter-sharing/protocol.md` with unseen
  screening seeds 111/112/113 and confirmation seeds 121/122/123.
- H6 is not launched. Its entry audit must first establish nonzero observed
  behavior coverage and nonconstant context. Fixed OD, fixed route paths,
  signal-only action, PPO reward, evaluation metrics, and the screening and
  confirmation decision rules remain frozen.

## 2026-08-29: H6 behavior-context entry audit

- The audit queried 16 intersections across four 15-minute bins. Observed rows
  covered 24/64 queries (37.500%), while only 15/64 (23.438%) had nonzero
  reliability and could modulate FiLM.
- Five distinct observed contexts were present. Nine intersections changed
  context over time, and every queried time bin showed spatial context variation,
  so the preregistered nonconstant-context entry condition passed.
- The audit is `PASS_WITH_CAVEATS`: only 9/16 intersections receive any effective
  context, maximum trip count is two, and mean effective reliability is 0.245.
  These limits are frozen in the interpretation rather than hidden or imputed.
- Artifacts were written to
  `outputs/behavior_signal_summary/dbh_redesign_h6_pre_run/`.

## 2026-08-29: H6 implementation, failure, recovery, and smoke

- Implemented Shared-DBH-FiLM-PPO as the H4 shared actor/critic and pooled
  per-intersection-rollout design plus the H5 reliability-aware,
  identity-initialized FiLM context. No action, reward, OD, route path, or
  evaluation metric changed.
- The first candidate smoke attempt failed before episode 1 because PPOAgent had
  temporarily built a 16-dimensional behavior-appended control layer while H6's
  control-only branch required 12 dimensions. The traceback and status were
  retained.
- The fix recreated the exact H4 control initialization from the saved
  pre-construction CPU RNG state, then initialized the additional FiLM modules in
  a forked RNG scope. H6/H4/FiLM unit and config tests passed 19/19.
- A subsequent candidate run completed, but the generic full-log error scanner
  still saw the retained first traceback. The H6 runner was corrected to write
  retries to attempt-specific logs, preserving failed evidence without poisoning
  clean recovery status.
- The final clean smoke status is `COMPLETED=2`, `FAILED=0`. Baseline and
  candidate both completed one 300-step episode and final test; fixed-route and
  signal-only markers were present.

## 2026-08-29: H6 frozen 50-episode screening launched

- After the behavior-context audit, 19 passing unit/config tests, and 2/2 clean
  smoke completions, the preregistered H6 screen was launched with paired seeds
  111/112/113 and parallelism two.
- The six-run matrix contains Shared-PPO-LC and Shared-DBH-FiLM-PPO only. It uses
  50 episodes, 3600 train/test steps, CUDA, fixed OD and route paths, Scheme A
  reward, and signal-phase actions.
- Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0` with
  Shared-PPO-LC seeds 111 and 112 active. WSL available memory was approximately
  16.6 GB, swap use was zero, and GPU memory use was approximately 1.89/16.3 GB.
- Screening results will not be interpreted until all six frozen runs complete;
  no partial metric will change the seeds, threshold, architecture, or schedule.

## 2026-08-29: H6 screening health checkpoint 1

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 111 and 112 reached episodes 6/50 and 7/50,
  respectively; status PIDs 424 and 425 match the two live `run.py`
  processes under the single H6 controller PID 337.
- Both logs are current and retain the frozen fixed-route, signal-only boundary.
  No traceback, Killed event, CUDA/OOM, TypeError, phase/shape/action/reward/
  behavior-data error, stale row, or duplicate controller/run process was found.
- WSL available memory is approximately 15.2 GB, swap use is zero, and GPU
  memory use is approximately 1.98/16.3 GB. Parallelism remains frozen at two;
  no partial training metric was used to alter the protocol.

## 2026-08-29: H6 screening health checkpoint 2

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 111 and 112 both reached episode 38/50. Their status PIDs
  424 and 425 match the two live `run.py` processes under controller PID 337,
  and both logs were updated at the checkpoint.
- No traceback, Killed event, CUDA/OOM, TypeError, phase/shape/action/reward/
  behavior-data error, stale status, duplicate process, or control-boundary
  violation was found. Fixed routes and signal-only control remain active.
- WSL available memory is approximately 15.2 GB, swap use is zero, and GPU
  memory use is approximately 1.98/16.3 GB. The frozen two-worker schedule and
  all screening rules remain unchanged.

## 2026-08-29: H6 screening health checkpoint 3

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0` after
  Shared-PPO-LC seeds 111 and 112 completed all 50 episodes and final tests.
  Their logs and outputs remain preserved without interim paired interpretation.
- Shared-PPO-LC seed 113 and Shared-DBH-FiLM-PPO seed 111 were claimed next and
  reached episodes 18/50 and 10/50. Status PIDs 560 and 561 match the two live
  `run.py` processes under the single controller PID 337. The candidate log
  records nonzero FiLM diagnostics and the frozen behavior-conditioned shared
  policy marker.
- No traceback, Killed event, CUDA/OOM, TypeError, phase/shape/action/reward/
  behavior-data error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found. WSL available memory is about
  15.2 GB, swap use is zero, and GPU memory use is about 1.99/16.3 GB.

## 2026-08-29: H6 screening health checkpoint 4

- Status advanced to `COMPLETED=3`, `RUNNING=2`, `PENDING=1`, `FAILED=0` after
  Shared-PPO-LC seed 113 completed its 50 episodes and final test. All three
  frozen baseline runs are now complete, but no paired screening decision is
  made before all three candidate runs finish.
- Shared-DBH-FiLM-PPO seed 111 reached episode 33/50 with its nonzero FiLM
  diagnostic retained. Candidate seed 112 was newly claimed and had not yet
  completed episode 1; PIDs 561 and 602 both match live `run.py` processes under
  controller PID 337.
- No harmful runtime error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found. WSL available memory is about
  15.8 GB, swap use is zero, and GPU memory use is about 1.94/16.3 GB. The
  frozen two-worker schedule remains unchanged.

## 2026-08-29: H6 screening health checkpoint 5

- Status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0` after
  Shared-DBH-FiLM-PPO seed 111 completed all 50 episodes and its final test.
  Candidate seeds 112 and 113 are the final two frozen runs.
- Candidate seeds 112 and 113 reached episodes 19/50 and 5/50. PIDs 602 and 634
  match the two live `run.py` processes under controller PID 337. Both logs
  retain the H6 shared-policy marker, identity-initialized FiLM, nonzero FiLM
  diagnostics, fixed routes, and signal-only control.
- No harmful runtime error, stale status, duplicate process, or boundary
  violation was found. WSL available memory is about 15.2 GB, swap use is zero,
  and GPU memory use is about 2.01/16.3 GB. No screening result is interpreted
  until these final two runs complete.

## 2026-08-29: H6 screening health checkpoint 6

- Status remains `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
  Shared-DBH-FiLM-PPO seeds 112 and 113 reached episodes 42/50 and 27/50, with
  current logs and PIDs 602 and 634 matching the live processes under the single
  controller PID 337.
- No harmful runtime error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found. WSL available memory is about
  15.2 GB, swap use is zero, and GPU memory use is about 2.02/16.3 GB.
- The final candidate runs continue under the unchanged frozen screening
  protocol; partial episode metrics are retained only as health evidence.

## 2026-08-29: H6 screening completed and analyzed

- The six-run status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; no H6 screening controller or `run.py` process remained. Every log
  contained episode 50 and final test metrics, with zero harmful-error matches.
- Shared-DBH-FiLM-PPO won the paired queue comparison on seeds 112 and 113 and
  lost seed 111, yielding 2/3 wins. Mean paired changes were 0.150% queue,
  0.014% travel time, 0.872% delay, and -0.008% throughput.
- The frozen screening gate passed because the 2/3 queue-win rule, all mean
  guardrails, nonzero behavior-conditioning diagnostics, and the runtime audit
  passed. The 10% target did not pass and is not claimed; seed 111's 3.048%
  queue degradation is retained.
- Analysis artifacts were written to
  `outputs/behavior_signal_summary/dbh_redesign_h6_screening_50ep/`, including
  per-seed, mean/std, paired-improvement, run-integrity, and screening-decision
  files. No seed, metric, architecture, or threshold changed after inspection.

## 2026-08-29: H6 independent confirmation launched

- The frozen next step is H6 independent 200-episode confirmation, not another
  result-dependent architecture search. Seeds 121/122/123 are disjoint from the
  screening seeds and remain paired between Shared-PPO-LC and
  Shared-DBH-FiLM-PPO.
- The pre-run audit passed with fixed OD and route paths, signal-only actions,
  unchanged Scheme A reward and PPO objective, 3600 train/test steps, CUDA, and
  parallelism two. Sparse behavior coverage remains an interpretation caveat.
- Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0` with
  Shared-PPO-LC seeds 121 and 122 active under controller PID 431. WSL available
  memory was about 16.6 GB, swap use was zero, and GPU memory use was about
  1.87/16.3 GB.

## 2026-08-29: H6 confirmation health checkpoint 1

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 15/200 and 25/200. Their
  status PIDs 441 and 442 match the two live `run.py` processes under the single
  confirmation controller PID 431, and both logs are current.
- No traceback, Killed event, CUDA/OOM, TypeError, phase/shape/action/reward/
  behavior-data error, stale row, duplicate process, or fixed-route and
  signal-only boundary violation was found.
- WSL available memory is about 15.2 GB, swap use is zero, and GPU memory use is
  about 1.96/16.3 GB. Parallelism and all frozen independent-confirmation fields
  remain unchanged.

## 2026-08-29: H6 confirmation health checkpoint 2

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 48/200 and 59/200. Their
  status PIDs still match live processes under the single controller, and both
  logs are current.
- No harmful runtime error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found. WSL available memory is about
  15.3 GB, swap use is zero, and GPU memory use is about 1.96/16.3 GB.
- The independent confirmation continues unchanged; partial metrics do not alter
  the seed set, architecture, threshold, or scheduling order.

## 2026-08-29: H6 confirmation health checkpoint 3

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 83/200 and 94/200, with
  matching live PIDs and current logs under the single controller.
- No harmful runtime error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found. WSL available memory is about
  15.2 GB, swap use is zero, and GPU memory use is about 1.96/16.3 GB.
- Parallelism, seeds, evaluation metrics, and confirmation thresholds remain
  frozen; no partial metric is used for adaptation.

## 2026-08-29: H6 confirmation health checkpoint 4

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 95/200 and 106/200, with
  matching live PIDs and current logs under controller PID 431.
- No harmful runtime error, stale status, duplicate process, or fixed-route and
  signal-only boundary violation was found. WSL available memory is about
  15.3 GB, swap use is zero, and GPU memory use is about 2.03/16.3 GB.
- The frozen confirmation protocol continues unchanged; the activity remains a
  health checkpoint rather than an interim effectiveness analysis.

## 2026-08-29: H6 confirmation analyzer frozen before completion

- Added `scripts/summarize_dbh_h6_confirmation.py` while the independent runs
  were still active. The analyzer encodes the preregistered 10% mean queue
  threshold, 2/3 paired-win rule, one-percent travel/delay/throughput guardrails,
  behavior-conditioning diagnostics, and harmful-error audit.
- The analyzer refuses incomplete six-run status files and writes per-seed,
  mean/std, paired-improvement, integrity/diagnostic, and final-decision
  artifacts only after all frozen runs complete.
- Seven focused summarizer tests passed, including rejection of small queue gains
  and missing behavior diagnostics. This locks the decision logic before any H6
  confirmation result is available.
- A direct analyzer invocation against the current `0/2/4/0` status exited with
  `RuntimeError: H6 confirmation is incomplete`, verifying that partial pairs
  cannot accidentally produce decision artifacts.

## 2026-08-29: H6 confirmation health checkpoint 5

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 105/200 and 116/200. Status
  PIDs 441 and 442 match the two live `run.py` processes under the single
  controller PID 431, and both logs are current.
- Full-log and recent-tail scans found no traceback, Killed event, CUDA/OOM,
  TypeError, phase/shape/action/reward/behavior-data error, stale status,
  duplicate process, or fixed-route and signal-only boundary violation.
- WSL available memory is about 15.3 GB, swap use is zero, and GPU memory use is
  about 2.02/16.3 GB. Parallelism, seeds, architecture, metrics, and frozen
  confirmation thresholds remain unchanged; no partial effectiveness analysis
  was performed.

## 2026-08-29: Cross-hypothesis evidence registry and H6 checkpoint 6

- Added `scripts/build_dbh_redesign_evidence_registry.py` and four focused unit
  tests. Fourteen registry and summarizer tests pass in the frozen WSL research
  environment.
- The generated H1-H6 ledger explicitly separates screening-only evidence,
  completed independent confirmation, and pending confirmation. It reports no
  candidate satisfying the complete frozen success rule. H4 Shared-PPO-LC is
  retained only as the strongest confirmed directional effect (1.336% mean queue
  improvement, 3/3 wins) and remains rejected under the 10% target.
- H6 is recorded as `CONFIRMATION_RUNNING` with no partial confirmation metric
  exposed or ranked. The registry is in
  `outputs/behavior_signal_summary/dbh_redesign_evidence_registry/` and can be
  regenerated after the locked H6 analyzer finishes.
- H6 status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 110/200 and 121/200 under
  controller PID 431 and run PIDs 441/442. Full-log harmful-error counts remain
  zero.
- WSL available memory is about 15.3 GB, swap use is zero, and GPU memory use is
  about 2.03/16.3 GB. No protocol field, architecture, seed, or threshold changed.

## 2026-08-29: H6 confirmation health checkpoint 7

- A five-minute read-only watch confirmed continued progress without a status
  transition: `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 121 and 122 reached episodes 117/200 and 128/200.
- The single controller PID 431 and run PIDs 441/442 remain live. Full-log
  harmful-error counts are zero, controller stderr is empty, and each active log
  retains fixed-route, disabled-guidance/reroute/dynamic-assignment, and
  signal-only evidence.
- WSL available memory is about 15.25 GB, swap use is zero, and GPU memory use is
  about 2.03/16.3 GB. The frozen schedule and decision rule remain unchanged.

## 2026-08-29: H6 confirmation health checkpoint 8

- A ten-minute read-only watch showed continuous episode progress from 117/128
  to 128/140 for Shared-PPO-LC seeds 121/122. Batch status remains
  `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- Controller PID 431 and run PIDs 441/442 remain matched. Full-log harmful-error
  counts are zero, controller stderr is empty, and fixed-route/signal-only
  boundary markers remain present in both logs.
- WSL available memory is about 15.25 GB, swap use is zero, and GPU memory use is
  about 2.04/16.3 GB. No partial effectiveness result was inspected or used.

## 2026-08-30: H6 confirmation health checkpoint 9

- Batch status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
  All three Shared-PPO-LC baselines and Shared-DBH-FiLM-PPO seed 121 completed
  200 episodes and final testing with exit code zero.
- The final candidate runs are Shared-DBH-FiLM-PPO seeds 122 and 123 at episodes
  84/200 and 10/200 under PIDs 921 and 952. Both logs are current and include
  nonzero reliability plus FiLM scale/shift diagnostics.
- Full-log harmful-error counts are zero, controller stderr is empty, and each
  active log retains fixed-route, disabled-guidance/reroute/dynamic-assignment,
  and signal-only evidence. Controller PID 431 remains unique.
- WSL available memory is about 15.19 GB, swap use is zero, and GPU memory use is
  about 2.23/16.3 GB. No partial paired effectiveness analysis was performed.

## 2026-08-30: H6 confirmation health checkpoint 10

- Batch status advanced to `COMPLETED=5`, `RUNNING=1`, `PENDING=0`, `FAILED=0`.
  Shared-DBH-FiLM-PPO seed 122 completed 200 episodes and final testing with exit
  code zero. The sole remaining run is candidate seed 123 at episode 158/200.
- Run PID 952 remains attached to the unique controller PID 431. Its complete
  log has zero harmful-error matches, controller stderr is empty, fixed-route and
  signal-only markers remain present, and FiLM diagnostics are nonzero through
  update 40.
- WSL available memory is about 17.06 GB, swap use is zero, and GPU memory use is
  about 1.85/16.3 GB. The locked analyzer remains deferred until `COMPLETED=6`.

## 2026-08-30: H6 independent confirmation completed and analyzed

- The frozen H6 status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; no H6 controller or `run.py` process remained. All six rows reached
  episode 200 and exited with code zero.
- The preregistered analyzer reports 3/3 paired queue wins and mean improvements
  of 1.524% queue, 0.139% travel time, -0.517% delay, and 0.004% throughput.
  One-percent guardrails, behavior-use diagnostics, completion integrity, and the
  harmful-error audit pass.
- The frozen 10% queue threshold fails, so `confirmation_success=false`. H6 is
  rejected under the preregistered success rule; its small reproducible
  directional effect is retained and is not relabeled as target attainment.
- A reporting-only integrity correction replaced an inherited 50-episode marker
  with explicit episode-200, status-last-episode, exit-code, and completion checks.
  The decision metrics and thresholds were unchanged. Seventeen focused H4/H6,
  analyzer, and evidence-registry tests pass in the CUDA research environment.
- Analysis artifacts are in
  `outputs/behavior_signal_summary/dbh_redesign_h6_confirmation_200ep/`. The H1-H6
  evidence ledger was regenerated and still contains no candidate satisfying the
  complete frozen success rule.

## 2026-08-30: H7 orthogonal hypothesis selected and frozen

- Selected H7 `Shared-DBH-LogitResidual-PPO` against `Shared-PPO-LC`. It adds a
  zero-initialized, reliability-gated behavior residual directly to actor phase
  logits while keeping the H4 shared control backbone, critic, PPO objective,
  reward, action space, OD, and route paths unchanged.
- H7 is not a post-result FiLM retune. It tests whether sparse behavior context is
  more useful at the action head than in hidden-feature modulation. The candidate
  must exactly collapse to the baseline at initialization and for zero-reliability
  fallback observations.
- Screening seeds 131/132/133 and independent confirmation seeds 141/142/143 are
  frozen before implementation. The existing 2/3 screening gate, 10% confirmation
  target, one-percent guardrails, residual diagnostics, and harmful-error rule are
  unchanged.
- The protocol is recorded in
  `experiments/h7-behavior-conditioned-logit-residual/protocol.md`, with the
  selection rationale in
  `outputs/behavior_signal_summary/dbh_redesign_h7_pre_run/hypothesis_selection.md`.
  No H7 smoke, screening, confirmation, or training process has been launched.

## 2026-08-30: H7 implemented and entry gates passed

- Added the frozen actor-only residual-logit implementation, H7 model registry,
  six smoke/screen/confirmation configs, unique job matrices, launch wrappers,
  source/config pre-run audit, and mechanism/config tests. No route, demand,
  action, reward, world, or evaluation code was changed.
- The candidate retains H4's shared actor control path and control-only critic.
  The only new trainable path is `reliability * W2(tanh(W1 behavior_context))`
  added to phase logits, with width 32 and zero-initialized `W2`.
- H4/H6/H7 implementation and frozen-decision tests pass 20/20. The pre-run
  audit passes 115 checks, including fixed route, signal-only control, disabled
  behavior reward/guidance/rerouting/dynamic assignment, unique paths, and frozen
  seeds 131/132/133 and 141/142/143.
- Both seed-131 smoke runs completed at episode 1 with exit code zero and exactly
  equal final metrics. No harmful runtime error occurred. The 300-step smoke did
  not fill the rollout buffer; nonzero gradient capability is unit-tested, while
  the frozen screening analyzer requires nonzero runtime residual diagnostics in
  every candidate seed before H7 can advance.
- H7 screening is authorized but has not yet launched. Independent confirmation
  remains unauthorized until the complete six-run screening decision passes.

## 2026-08-30: H7 frozen screening launched

- After all entry gates passed, launched exactly the preregistered six-run H7
  screening matrix: Shared-PPO-LC versus Shared-DBH-LogitResidual-PPO on paired
  seeds 131/132/133, 50 episodes, 3600 train/test steps, CUDA, and maximum
  parallelism two.
- The H7 screening analyzer and its residual-diagnostic decision tests were
  frozen before launch. It requires at least 2/3 queue wins, all one-percent
  guardrails, nonzero observed reliability-conditioned residuals, exact zero
  fallback residual, and zero harmful runtime errors.
- Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`, with
  Shared-PPO-LC seeds 131 and 132 active under WSL controller PID 351 and run
  PIDs 434/433. Windows controller PID is 65164.
- Initial WSL available memory is about 16.6 GB, swap use is zero, and GPU memory
  use is about 2.11/16.3 GB. No partial effectiveness metric will be used while
  the batch is active.

## 2026-08-30: H7 screening health checkpoint 1

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 131 and 132 both completed episode 1/50 with matching live
  processes under the unique H7 controller.
- Both logs confirm the fixed Changsha route, signal-only control, disabled
  behavior reward/guidance/rerouting/dynamic assignment, CUDA, shared parameters,
  and per-intersection GAE.
- No traceback, Killed event, CUDA/OOM, TypeError, phase/shape/action/reward/
  behavior-data error, stale row, or duplicate process was found. Partial episode
  metrics are retained only as health evidence and are not compared.

## 2026-08-30: H7 screening health checkpoint 2

- Batch status advanced to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
  All three Shared-PPO-LC baselines and Shared-DBH-LogitResidual-PPO seed 131
  completed 50 episodes; no partial paired-effectiveness analysis was performed.
- The remaining candidate runs are seeds 132 and 133 at episodes 35/50 and 13/50
  under PIDs 574 and 585. Both logs are current under the unique WSL controller
  PID 351 and Windows controller PID 65164.
- Each active log retains fixed-route, signal-only, disabled-guidance/reroute/
  dynamic-assignment markers. Runtime H7 diagnostics show nonzero observed
  reliability-conditioned residuals and exact zero fallback residuals.
- Explicit harmful-error matches are zero, controller stderr contains no runtime
  error, WSL available memory is about 15.19 GB, swap use is zero, and GPU memory
  use is about 2.24/16.30 GB. The frozen analyzer remains deferred until all six
  runs complete.

## 2026-08-30: H7 screening completed and rejected

- The frozen H7 batch reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; all rows reached episode 50 and exited with code zero. No H7
  controller or `run.py` process remains.
- The preregistered analyzer reports 1/3 paired queue wins and mean improvements
  of -0.733% queue, -0.159% travel time, -0.947% delay, and -0.015% throughput.
  One-percent mean guardrails, completion integrity, residual diagnostics, and
  the harmful-error audit pass.
- Nonzero observed-context residuals and exact zero fallback residuals show that
  H7 exercised its intended actor mechanism. The frozen 2/3 queue-win gate fails,
  so H7 is rejected at screening and independent confirmation is not authorized.
- Four frozen-analyzer tests pass. Analysis artifacts are in
  `outputs/behavior_signal_summary/dbh_redesign_h7_screening_50ep/`.

## 2026-08-30: H8 critic-only hypothesis selected and frozen

- Selected H8 `Shared-DBH-Critic-FiLM-PPO` against `Shared-PPO-LC`. The actor is
  exactly H4 and never reads behavior; only the shared critic receives the exact
  H6 six-dimensional context through identity-initialized, reliability-aware
  FiLM.
- H8 completes the causal-location decomposition motivated by H6 joint
  conditioning and H7 actor-only failure. It tests whether sparse behavior
  context is useful for value and advantage estimation without directly
  perturbing phase logits.
- Screening seeds 151/152/153 and independent confirmation seeds 161/162/163 are
  frozen before implementation. The same 2/3 screening gate, 10% confirmation
  target, one-percent guardrails, and no-error rule remain unchanged.
- The protocol is recorded in
  `experiments/h8-critic-only-behavior-conditioning/protocol.md`. No H8 smoke,
  screening, confirmation, or training process has been launched.

## 2026-08-30: H8 implemented and entry gates passed

- Added the frozen critic-only FiLM implementation, H8 model registry, six
  smoke/screen/confirmation configs, unique job matrices, launch wrappers,
  source/config/no-future-data audit, mechanism tests, and frozen screening
  analyzer. No route, demand, action, reward, world, or evaluation code changed.
- The candidate actor is exactly H4 and ignores all behavior columns. The shared
  critic alone receives the H6 six-dimensional context through a zero-initialized,
  reliability-gated FiLM path. H4-H8 regression, mechanism, matrix, and decision
  tests pass 31/31; the pre-run audit passes 123 checks.
- Both seed-151 smoke runs completed at episode 1 with exit code zero and exactly
  equal final metrics: travel time 106.1875, queue 10.8146, delay 0.1719, and
  throughput 96. No harmful runtime error occurred.
- The 300-step smoke did not fill the rollout buffer. Nonzero critic-only gradients
  and exact fallback are unit-tested; the frozen screening analyzer requires
  nonzero runtime critic diagnostics in every candidate seed.
- Protocol and analyzer SHA-256 values were recorded in the smoke report before
  screening. H8 screening is authorized but has not yet launched. Independent
  confirmation remains unauthorized.

## 2026-08-30: H8 frozen screening launched

- After all H8 entry gates passed, launched exactly the preregistered six-run
  screening matrix: Shared-PPO-LC versus Shared-DBH-Critic-FiLM-PPO on paired
  seeds 151/152/153, 50 episodes, 3600 train/test steps, CUDA, and maximum
  parallelism two.
- The H8 protocol and screening analyzer were frozen before launch. The analyzer
  requires at least 2/3 queue wins, the original one-percent guardrails,
  nonzero critic-only FiLM diagnostics with exact fallback, finite value-quality
  diagnostics, and zero harmful runtime errors.
- Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 151 and 152 reached episode 1 under WSL controller PID 345
  and run PIDs 433/434; Windows controller PID is 62408.
- The controller and run processes match their status rows. Both logs are current
  and retain the fixed-route, signal-only experiment boundary. No traceback,
  Killed event, CUDA/OOM, TypeError, or phase/shape/action/reward/behavior-data
  error was found.
- WSL available memory is about 16.57 GB, swap use is zero, and GPU memory use is
  about 2.97/16.30 GB. No partial effectiveness comparison was performed while
  the frozen batch is active.

## 2026-08-30: H8 screening health checkpoint 1

- Status remains `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
  Shared-PPO-LC seeds 151 and 152 reached episodes 2/50 and 3/50, respectively,
  with live PIDs matching the status rows and the unique H8 controller.
- Both logs confirm the frozen Changsha route, signal-phase-only action,
  disabled route guidance/rerouting/dynamic assignment, shared H4 network, and
  per-intersection GAE. The post-launch protocol and analyzer hashes exactly
  match their preregistered values.
- No traceback, Killed event, CUDA/OOM, TypeError, stale row, duplicate run, or
  phase/shape/action/reward/behavior-data error was found. Existing pandas
  `FutureWarning` messages from the behavior loader are recorded as nonfatal
  technical debt and are not changed while the batch is active.
- WSL available memory is about 15.27 GB, swap use is zero, and GPU memory use is
  about 3.06/16.30 GB. No partial paired-effectiveness analysis was performed.

## 2026-08-30: H8 screening health checkpoint 2

- A five-minute continuous health window collected six status samples without
  changing the experiment. Every sample remained `COMPLETED=0`, `RUNNING=2`,
  `PENDING=4`, `FAILED=0`, with zero harmful-log matches.
- Shared-PPO-LC seeds 151 and 152 advanced from episodes 4/50 and 4/50 to
  episodes 7/50 and 9/50 under PIDs 433/434. The different run speeds are not a
  stale condition because both log files continued to receive new episode lines.
- The unique H8 controller remained live, process identities matched the status
  rows, WSL available memory stayed near 15.27 GB, swap remained zero, and GPU
  memory stayed near 3.05/16.30 GB. No partial effectiveness comparison was made.

## 2026-08-30: H8 screening health checkpoint 3

- A second five-minute monitoring window collected six healthy samples. Status
  remained `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`, and every sample
  had zero harmful-log matches.
- Shared-PPO-LC seeds 151 and 152 advanced from episodes 10/50 and 12/50 to
  episodes 15/50 and 17/50. Temporary log ages around 80 seconds recovered with
  new episode lines and were within observed episode runtime, so neither row was
  classified as stale.
- The unique controller and run PIDs remained unchanged and matched the status
  file. WSL available memory was about 15.26 GB with zero swap use. GPU memory
  was about 2.37/16.30 GB at the final between-update sample. No partial
  effectiveness comparison or experiment adaptation was performed.

## 2026-08-30: H8 screening health checkpoint 4

- A third five-minute monitoring window collected six additional healthy
  samples. Status stayed `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`,
  with no harmful match in either active log or controller stderr.
- Shared-PPO-LC seeds 151 and 152 progressed from episodes 17/50 and 19/50 to
  episodes 24/50 and 26/50. Both logs remained fresh, and the controller plus
  run PIDs continued to match the frozen job matrix.
- WSL available memory remained about 15.26 GB, swap use was zero, and GPU
  memory was about 2.37/16.30 GB at the final sample. No effectiveness result,
  seed comparison, threshold change, or adaptive configuration change was made.

## 2026-08-30: H8 screening health checkpoint 5

- A fourth five-minute monitoring window collected six healthy samples. Status
  remained `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`; no active-log or
  controller-stderr harmful error was found.
- Shared-PPO-LC seeds 151 and 152 advanced from episodes 25/50 and 28/50 to
  episodes 33/50 and 35/50. Logs remained current and process identities stayed
  consistent with the frozen status rows.
- WSL available memory was about 15.26 GB, swap remained zero, and GPU memory
  was about 2.36/16.30 GB at the final sample. The batch remained unchanged and
  no partial paired-effectiveness analysis was performed.

## 2026-08-30: H8 screening completed and rejected

- The frozen H8 batch reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; every row reached episode 50 with exit code zero. No H8 controller
  or `run.py` process remains.
- Post-run protocol and analyzer hashes match their preregistered values. The
  frozen analyzer reports 1/3 paired queue wins and mean improvements of 0.007%
  queue, 0.022% travel time, 0.117% delay, and effectively 0.000% throughput.
- All one-percent guardrails pass. Candidate diagnostics show nonzero critic
  conditioning, finite value metrics, and exact zero fallback value shift. No
  harmful runtime error was found.
- The frozen 2/3 queue-win screening gate fails, so H8 is rejected and
  confirmation seeds 161/162/163 are not authorized. The negative result is
  retained in the evidence registry rather than being tuned away.
- Ten frozen analyzer/evidence-registry tests pass. The registry now contains
  eight hypotheses, no confirmed success, and H6 as the strongest confirmed
  directional evidence at 1.524% mean queue improvement.

## 2026-08-30: H9 information-support hypothesis selected and frozen

- Selected H9 `Shared-DBH-OnlineVType-FiLM-PPO` against `Shared-PPO-LC` as a
  controlled upper-bound test of behavior-information support. H9 retains the
  exact H6 architecture and changes only the source of behavior context.
- Both methods will use the same frozen spatially heterogeneous typed route.
  Vehicle IDs, departure times, OD, and route edges remain unchanged. The
  candidate may derive Calm/Neutral/Aggressive composition only from vehicles
  currently present on each intersection's incoming lanes.
- The online provider is forbidden from reading future departures, future state,
  reward, return, evaluation metrics, or from mutating vehicle type or route.
  It is an oracle-style diagnostic and not a deployable real-data method.
- Screening seeds 171/172/173 and independent confirmation seeds 181/182/183 are
  frozen. Screening remains unauthorized until source/config/no-future-data
  audits, exact fallback and non-mutation tests, a 0.50 coverage probe over at
  least 12/16 intersections, and paired smoke pass.
- The protocol is recorded at
  `experiments/h9-synchronized-online-behavior-support/protocol.md`. No H9 smoke,
  screening, confirmation, or training process has been launched.

## 2026-08-30: H9 implementation and pre-run gates completed

- Implemented `OnlineVTypeBehaviorProvider` as a read-only current-step source.
  It queries only current vehicles on incoming lanes and their current SUMO
  type IDs. Empty lanes use the exact uniform/unobserved fallback; unknown types
  fail closed and are retained in diagnostics.
- Implemented `Shared-DBH-OnlineVType-FiLM-PPO` by subclassing the exact H6
  shared FiLM agent. No PPO objective, optimizer, action, reward, OD, departure,
  route path, or vehicle dynamics change was introduced by the candidate.
- Added frozen smoke/screen/confirmation configs and a runner on the audited
  `changsha4x4_behavior_spatially_heterogeneous` network. Screening seeds are
  171/172/173 and confirmation seeds 181/182/183; confirmation remains blocked
  in the runner unless explicitly authorized after screening.
- Eleven H9/H6 tests pass. The pre-run audit passes 140 checks and verifies the
  frozen protocol/route/vType/profile hashes. Provider and candidate hashes are
  recorded in `research-state.yaml`.
- Froze `scripts/evaluate_dbh_h9_entry_gate.py` before smoke with SHA-256
  `6F1FC6AE1F8A8F51A64BDCA2F74901CAAAFC28D746835F7DE0F2F2F2BB8F22CD`.
  It evaluates only coverage, variation, process/log integrity, and experiment
  boundaries; it performs no smoke effectiveness comparison.

## 2026-08-30: H9 entry-gate reconciliation amendment before screening

- The first paired seed-171 smoke completed 2/2 with no harmful error and met
  the label, intersection, non-fallback, temporal, and spatial coverage gates.
  No smoke effectiveness comparison was performed.
- A subsequent protocol-compliance review, still before any 50ep launch, found
  that the runtime snapshot lacked an explicit per-query reconciliation field
  required by the frozen protocol. The underlying provider already computed
  labels from the deduplicated incoming IDs and the unit test checked exact
  counts, but the runtime evidence was not explicit enough.
- Added `reconciliation_checks`, `reconciliation_failures`, and
  `all_queries_reconciled` diagnostics and made the frozen entry gate require
  zero failures over all queries. Updated provider SHA-256 is
  `17802C552AB5D3F63DE7648247BD382E1C4A82E6D6AFD2B5915E15774CC5067E`;
  updated entry-gate analyzer SHA-256 is
  `502163796A60F4BE779030778E928BA884BC8DCDD2D3D09F4B5A73BAEB431A53`.
- Eleven tests and all 140 pre-run audit checks still pass. The first smoke is
  preserved under an audit-history directory and screening remains
  unauthorized until the stricter smoke is rerun and passes.

## 2026-08-30: H9 screening diagnostics and analyzer frozen

- Added runtime-only exactness diagnostics for the unchanged H6 FiLM networks:
  observed actor/critic output shifts and fallback actor/critic maximum shifts.
  The diagnostic uses a buffered observed state after the optimizer update but
  never changes training data, parameters, rewards, actions, or routes.
- Added the complete frozen H9 screen/confirmation analyzer. It requires 2/3
  queue wins, one-percent mean guardrails, six complete clean runs, baseline
  provider isolation, reconciled dense provider coverage, nonzero observed
  actor/critic conditioning, and exact zero fallback shifts. Confirmation also
  requires the frozen 10% mean queue criterion.
- Fifteen H9/H6/analyzer tests pass and the pre-run audit remains 140/140 PASS.
  Candidate SHA-256 is
  `E239FD8DAD3F70C4C67CFD58976DAFF94C3754E72DCD1967B052C713E3F284EC`;
  analyzer SHA-256 is
  `5CBDD9D18D12611FDA15995F34288258E97C01A3AD2668196CF936B5BE37DFEC`.
- Because candidate runtime code changed after the stricter reconciliation
  smoke, that smoke is also retained as audit history and the final paired
  seed-171 smoke must be rerun before screening authorization.

## 2026-08-30: H9 final entry gate passed

- The final paired seed-171 smoke completed 2/2 to episode 1 with no failed run
  or harmful runtime error. Both methods used the same frozen typed route and
  signal-only boundary; the baseline log contains no H9 provider marker.
- The frozen entry analyzer passes all 22 checks without comparing smoke
  effectiveness. The candidate observed all three vType labels at all 16
  intersections, with 0.9668 non-fallback fraction and both temporal and
  spatial composition variation.
- All 9,600 provider queries reconciled exactly against deduplicated incoming
  vehicle IDs; reconciliation failures and unknown vTypes were both zero.
- H9 50ep screening on frozen seeds 171/172/173 is now authorized at
  max_parallel=2. Confirmation seeds 181/182/183 remain unauthorized.

## 2026-08-30: H9 50ep screening launched

- Launched the six frozen H9 screening runs at max_parallel=2. Initial status is
  `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`; the active runs are
  Shared-PPO-LC seeds 171 and 172 under WSL PIDs 419 and 420.
- The unique H9 controller is WSL PID 337 (Windows host PID 56584). Both active
  logs confirm the audited spatially heterogeneous typed route, fixed route
  path marker, signal-only action, Scheme A reward, and disabled behavior
  reward/guidance/rerouting/dynamic assignment.
- Protocol, analyzer, provider, and candidate hashes match their frozen values
  after launch. No traceback, Killed event, CUDA/OOM, TypeError, or
  phase/shape/action/reward/behavior-data error was found.
- WSL available memory is about 16.64 GB, swap use is zero, and GPU memory is
  about 2.33/16.30 GB. No partial effectiveness comparison was performed; the
  running batch is now health-monitor-only until all six runs complete.

## 2026-08-30: H9 screening health checkpoint 1

- Current frozen-batch status is `COMPLETED=4`, `RUNNING=2`, `PENDING=0`,
  `FAILED=0`. The remaining candidate runs are seed 172 at episode 35/50 and
  seed 173 at episode 10/50 under WSL PIDs 513 and 522.
- Both active logs were updated within one second of the check. The unique H9
  controller remains WSL PID 337, process identities match the status rows,
  and no stale run or duplicate controller was found.
- Across all six logs there is no traceback, Killed event, TypeError, CUDA/OOM,
  or phase/observation/action/reward/behavior-data error. Protocol, analyzer,
  provider, and candidate hashes still match their frozen values.
- WSL available memory is about 14.72 GB, swap use is zero, and GPU memory is
  about 2.33/16.30 GB. No paired metrics or partial effectiveness comparison
  was read or interpreted while the batch remains active.

## 2026-08-31: H9 screening completed and rejected

- The frozen H9 batch completed `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; the last candidate run ended at 2026-08-30T23:06:29+08:00. The
  H9 controller and all `run.py` workers exited normally.
- Protocol, analyzer, online-provider, and candidate SHA-256 values still matched
  the preregistered values before analysis. All six logs contained zero Killed,
  traceback, TypeError, CUDA/OOM, or phase/observation/action/reward/behavior-data
  errors. At the final check, WSL available memory was 18.81 GB, swap use was
  zero, and GPU memory was 1.57/16.30 GB.
- Ran the unchanged frozen analyzer only after all six runs completed. H9 won
  queue in 1/3 paired seeds and produced mean improvements of 0.053% queue,
  0.012% travel time, -0.475% delay, and 0.023% throughput. The guardrails,
  provider integrity, baseline isolation, runtime boundary, nonzero actor/critic
  conditioning, and exact fallback checks all passed.
- The frozen screening gate failed because the required 2/3 queue wins were not
  achieved. Confirmation seeds 181/182/183 remain unauthorized. The result is
  retained as a clean negative controlled-upper-bound test rather than tuned.
- Added H9 to the evidence registry. The ledger now contains nine completed
  hypotheses, no confirmed success, no pending confirmation, and retains H6
  `Shared-DBH-FiLM-PPO` as the strongest independently confirmed directional
  effect at 1.524% queue improvement with 3/3 wins.

## 2026-08-31: H10 phase-structured pressure residual selected and frozen

- Selected H10 `Shared-PressureResidual-PPO` against `Shared-PPO-LC`. H9's dense
  active null result motivates leaving behavior fusion unchanged and testing an
  orthogonal control inductive bias.
- H10 adds a zero-initialized shared learnable coefficient times a topology-based,
  action-specific incoming-minus-linked-outgoing pressure vector to actor logits.
  It preserves the H4 shared actor/critic backbone, clipped PPO objective, Scheme
  A reward, signal action space, fixed OD, and frozen route paths; the critic is
  control-only and H10 has no behavior input.
- Froze screening seeds 191/192/193, independent confirmation seeds 201/202/203,
  50/200 episodes, 3,600 train/test steps, max_parallel=2, paired-win and
  one-percent guardrails, and the independent 10% confirmation criterion. The
  10% value is not used as a loss or post-result tuning objective.
- Protocol SHA-256 is
  `C5D920ED42259BE2EEF5443AD89A51AF2059FBCC342765E8A74A84F1F0CDFA53`.
  H10 is not implemented or authorized to run; topology, source, numerical,
  unit, probe, paired-smoke, and frozen-analyzer gates must pass first.

## 2026-08-31: H10 implementation frozen and static entry audit passed

- Implemented the read-only phase-pressure provider and the H4-compatible
  `Shared-PressureResidual-PPO` candidate. The candidate adds one shared scalar
  `alpha`, initialized exactly to zero, to multiply normalized action-specific
  pressure at the actor logits. The critic remains control-only.
- Added frozen smoke, 50ep screen, and 200ep confirmation configurations and a
  resumable paired runner. Seeds remain 191/192/193 for screening and
  201/202/203 for confirmation; max_parallel remains capped at two.
- Added and froze the complete H10 analyzer before smoke. It requires 2/3 paired
  queue wins, one-percent travel-time/delay/throughput guardrails, finite and
  nonconstant phase pressure, a nonzero learned residual, baseline isolation,
  and zero harmful errors. Confirmation additionally requires 10% mean queue
  reduction and is not authorized.
- Forty-four H10 plus H4/H7/H8/H9 regression tests passed. Existing YAML-loader
  ResourceWarnings were observed but did not fail tests. The pre-run audit passed
  all 168 checks and verified the implementation manifest, protocol, route, and
  road-network hashes.
- Only the paired seed-191 one-episode, 300-step smoke is authorized next. Smoke
  effectiveness will not be compared or used to alter H10.

## 2026-08-31: H10 paired smoke and frozen entry gate passed

- Completed the paired seed-191 smoke for `Shared-PPO-LC` and
  `Shared-PressureResidual-PPO`: `COMPLETED=2`, `FAILED=0`, episode 1/1, and 300
  train/test steps. No effectiveness comparison was performed.
- The frozen entry analyzer passed all 24 checks. Both runs preserved fixed route
  paths and signal-only control, no harmful error was found, and the baseline log
  remained isolated from the H10 provider and residual implementation.
- The candidate logged 48 pressure snapshots covering all 16 intersections. All
  16 produced finite nonconstant action-specific pressure and the preferred-phase
  union covered phases 0, 1, 2, and 3. Frozen normalization and read-only markers
  were present throughout.
- H10 50ep screening on seeds 191/192/193 is authorized at max_parallel=2.
  Independent confirmation seeds 201/202/203 remain unauthorized.

## 2026-08-31: H10 50ep screening launched

- Launched the six frozen H10 screening runs at max_parallel=2 after all entry
  gates passed. Initial state is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`,
  `FAILED=0`; active runs are Shared-PPO-LC seeds 191 and 192 under WSL PIDs
  413 and 414.
- The unique controller is WSL PID 331 (Windows host PID 70252). Both active logs
  confirm the frozen Changsha route, fixed route paths, signal-only control,
  disabled behavior input/reward, Scheme A reward, and signal-phase actions.
- Re-ran the 168-check static audit after launch; all frozen protocol,
  implementation, config, route, and road-network hashes still pass. No harmful
  error is present in the active logs.
- WSL available memory is about 16.61 GB, swap use is zero, and GPU memory is
  about 2.20/16.30 GB. No partial effectiveness result was read or interpreted;
  the batch is health-monitor-only until all six runs finish.

## 2026-08-31: H10 screening health checkpoint 1

- Current frozen-batch status is `COMPLETED=4`, `RUNNING=2`, `PENDING=0`,
  `FAILED=0`. Remaining candidate runs are seed 192 at episode 34/50 and seed
  193 at episode 15/50 under WSL PIDs 500 and 1001.
- The unique controller remains WSL PID 331. Both active logs were updated within
  seconds of the check, process identities match the status rows, and no stale or
  duplicate worker is present.
- All six logs remain free of traceback, Killed, TypeError, CUDA/OOM, and
  phase/observation/action/reward/behavior-data errors. The 168-check frozen hash
  and boundary audit still passes.
- Candidate runtime diagnostics remain active at all 16 intersections, all 16
  show nonconstant action pressure, preferred phases cover `[0, 1, 2, 3]`, and
  the learned residual is nonzero. These are mechanism-health checks only.
- WSL available memory is about 15.28 GB, swap use is zero, and GPU memory is
  about 2.27/16.30 GB. No paired metrics or partial effectiveness result was
  read or interpreted while the batch remains active.

## 2026-08-31: H10 screening completed and rejected

- The frozen H10 batch completed `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`. The H10 controller and all workers exited normally, and a harmful
  log scan found no traceback, Killed event, TypeError, CUDA/OOM, or
  phase/observation/action/reward/behavior-data error.
- Re-ran the frozen pre-run auditor after completion; all 168 checks passed.
  The unchanged frozen analyzer was then run once on the complete batch.
- H10 queue improvements by seed were -1.828% for seed 191, -0.602% for seed
  192, and -0.906% for seed 193. The candidate therefore achieved 0/3 queue
  wins and a -1.112% mean queue improvement.
- Mean travel-time, delay, and throughput improvements were -0.062%, -1.187%,
  and -0.019%, respectively. The delay guardrail failed; the screening gate and
  aspirational 10% target both failed.
- Mechanism diagnostics passed: all 16 intersections had finite nonconstant
  phase pressure, phases 0/1/2/3 were represented, and the learned residual was
  nonzero. This is retained as a valid negative mechanism-active result.
- H10 confirmation seeds 201/202/203 were not launched and remain unauthorized.
  Added H10 to the evidence registry; the ledger now contains ten completed
  hypotheses and no confirmed success under the frozen rule.

## 2026-08-31: H11 causal temporal-delta state selected and frozen

- Selected `Shared-TemporalDelta-PPO` against `Shared-PPO-LC` after an outer-loop
  review of H1-H10. H11 asks whether a growing and a dissipating lane-count state
  need to be distinguished through one-step causal change.
- Froze a single intervention:
  `d_t = clip((x_t - x_(t-1)) / 20.0, -1.0, 1.0)`. The current H4 observation,
  PPO objective, GAE, optimizer, Scheme A reward, signal action, fixed OD, and
  fixed route paths remain unchanged; behavior input is disabled for isolation.
- The candidate must preserve exact H4 initialization in existing actor/critic
  columns and initialize only the new delta columns to zero. The first decision
  of every episode uses zero delta, and action-time delta must remain aligned
  with the cached rollout transition.
- Froze smoke seed 211, screening seeds 211/212/213, confirmation seeds
  221/222/223, 50/200 episodes, 3,600 train/test steps, max_parallel=2, the 2/3
  queue-win screen gate, one-percent guardrails, and the independent 10%
  confirmation rule.
- Protocol SHA-256 is
  `9CFAE52E4EE4E8B58C4E6B351B456CCC8B4E8A65580647C1B14F375D3CE20446`.
  H11 is not implemented or authorized to run. The complete source, unit, hash,
  probe, smoke, mechanism, baseline-isolation, and frozen-analyzer entry gates
  must pass first.

## 2026-08-31: H11 implementation frozen and static entry audit passed

- Implemented the frozen causal one-step lane-count transform and
  `Shared-TemporalDelta-PPO`. Both actor and critic receive the same bounded
  action-time delta while current H4 lane-count/phase inputs remain unchanged.
- Added a fail-closed causal cache: repeated action/probability feature builds are
  idempotent, the action-time delta is stored with the transition, the next state
  uses `x_(t+1)-x_t`, and reset clears cross-episode history.
- Added frozen smoke/screen/confirmation configs, a resumable paired runner,
  mechanism-aware entry gate, complete analyzer, and implementation manifest.
  Seeds remain 211/212/213 for screening and 221/222/223 for confirmation.
- Fifteen H11-specific tests and 34 combined H4/H10/H11 regression tests passed.
  Existing YAML-loader ResourceWarnings were retained as nonfatal upstream
  warnings. The static pre-run audit passed all 177 checks.
- Only the seed-211 paired 300-step smoke is authorized next at max_parallel=1.
  Smoke effectiveness will not be compared. Screening and confirmation remain
  unauthorized until their respective frozen gates pass.

## 2026-08-31: H11 initial smoke failed the learned-column entry checks

- The paired seed-211 smoke completed `COMPLETED=2`, `FAILED=0`, with no harmful
  runtime error and with fixed-route, signal-only markers in both logs.
- Temporal input diagnostics passed: 16/16 intersections produced finite,
  nonconstant deltas and the batch contained both positive and negative changes.
- The frozen gate failed only `diagnostic_present`,
  `actor_temporal_columns_learned`, and `critic_temporal_columns_learned`.
  Investigation found inherited `update_interval=1024` versus about 30 action
  transitions in the 300-step smoke; `q_loss=0.0` confirmed no update occurred.
- Archived the complete original smoke and failed gate. No paired effectiveness
  comparison was performed. Entry-Gate Amendment 1 sets update_interval=16 for
  both smoke methods only; formal configs, delta, seeds, metrics, and thresholds
  remain frozen. Rehash, audit, and a fresh smoke rerun are required.

## 2026-08-31: H11 Entry-Gate Amendment 1 refrozen

- Updated the frozen implementation manifest for the symmetric smoke-only
  `update_interval=16` probe correction and retained the original smoke plus its
  failed gate as negative integration evidence.
- Re-ran the H11 static auditor after rehashing; all 181 checks passed. The audit
  verifies that formal 50/200ep configurations retain their inherited optimizer
  schedule and that no route, reward, action, seed, metric, or threshold changed.
- Re-ran 34 H4/H10/H11 regression tests with `unittest`; all passed. The Python
  environment has no pytest package, and the existing YAML-loader ResourceWarnings
  remain nonfatal.
- Authorized only a fresh paired seed-211, one-episode, 300-step smoke at
  max_parallel=1. H11 50ep screening and 200ep confirmation remain unauthorized.

## 2026-08-31: H11 amended smoke passed the frozen entry gate

- The fresh paired smoke completed both seed-211 runs to episode 1 with no
  failure, harmful error, stale process, or boundary violation. No smoke
  effectiveness comparison was performed.
- The unchanged entry gate passed all 30 checks. The candidate logged 32 temporal
  snapshots; all 16 intersections had finite nonconstant delta, and positive and
  negative changes were both observed at all 16 intersections.
- Optimizer-update diagnostics were present. Actor and critic temporal-column
  norms were 0.072793096 and 0.084511861, respectively, while the baseline log
  remained isolated from the H11 implementation.
- The post-smoke static audit passed 181/181 checks. With no active H11 worker,
  about 18.4 GB WSL memory available, zero swap use, and about 1.55/16.30 GB GPU
  memory used, the frozen 50ep screen is authorized at max_parallel=2.
- Confirmation seeds 221/222/223 remain unauthorized until the complete screening
  batch passes the preregistered paired queue, guardrail, mechanism, and error gates.

## 2026-08-31: H11 50ep screening launched

- Launched the six frozen paired screening runs on seeds 211/212/213 at
  max_parallel=2. Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`,
  `FAILED=0`; active baseline workers are WSL PIDs 421 and 422 under the unique
  controller PID 337.
- Both active logs confirm fixed OD, the frozen Changsha route path, signal-only
  control, disabled rerouting/route guidance/dynamic assignment, Scheme A reward,
  signal-phase actions, and disabled behavior input.
- Initial harmful-log scan found no traceback, Killed event, TypeError, CUDA/OOM,
  or phase/observation/action/reward/behavior-data error. WSL available memory is
  about 16.2 GB, swap use is zero, and GPU memory is about 2.18/16.30 GB.
- No partial paired metric or effectiveness result was read. The batch remains
  health-monitor-only until all six runs finish; confirmation is unauthorized.

## 2026-08-31: H11 screening health checkpoint 1

- Current status is `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`.
  Shared-PPO-LC seeds 211 and 212 completed normally; the controller automatically
  started baseline seed 213 and candidate seed 211 under WSL PIDs 498 and 523.
- At the checkpoint, active runs were at episodes 7/50 and 2/50. All logs remain
  free of traceback, Killed events, TypeError, CUDA/OOM, and phase/observation/
  action/reward/behavior-data errors.
- WSL available memory remained about 15.6 GB, swap use was zero, and GPU memory
  was about 2.24/16.30 GB. No partial effectiveness result was inspected.

## 2026-08-31: H11 screening health checkpoint 2

- Current status is `COMPLETED=3`, `RUNNING=2`, `PENDING=1`, `FAILED=0`; all
  three Shared-PPO-LC baseline runs completed normally.
- Candidate seeds 211 and 212 were active at episodes 32/50 and 3/50. The single
  remaining pending job is candidate seed 213, and the unique controller remains
  responsible for acquisition.
- Available WSL memory was about 14.9 GB, swap use remained zero, and GPU memory
  was about 2.31/16.30 GB. Harmful-log checks remained clean, and no partial
  effectiveness result was inspected.

## 2026-08-31: H11 screening health checkpoint 3

- Current status is `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
  Candidate seed 211 completed normally, and the final pending candidate seed 213
  was acquired by the unique controller.
- Candidate seeds 212 and 213 were active at episodes 22/50 and 1/50. Logs remained
  current and free of harmful runtime errors. No partial effectiveness result was
  inspected, and confirmation remained unauthorized.

## 2026-08-31: H11 screening health checkpoint 4

- Current status is `COMPLETED=5`, `RUNNING=1`, `PENDING=0`, `FAILED=0`.
  Candidate seed 212 completed normally; only candidate seed 213 remains active,
  at episode 27/50 under WSL PID 660.
- Harmful-log checks remain clean, resources remain stable with zero swap use,
  and no partial effectiveness result has been inspected. Confirmation remains
  unauthorized pending the complete frozen analysis.

## 2026-08-31: H11 screening completed and rejected

- The frozen H11 batch completed `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; the controller and all workers exited normally. Harmful-log scanning
  found no traceback, Killed event, TypeError, CUDA/OOM, or phase/observation/
  action/reward/behavior-data error.
- Re-ran the static auditor after completion; all 181 checks passed. The frozen
  analyzer was then run once on the complete batch.
- Paired queue improvements were +1.491% for seed 211, -0.230% for seed 212, and
  -3.504% for seed 213. H11 therefore achieved 1/3 queue wins and -0.748% mean
  queue improvement.
- Mean travel-time, delay, and throughput improvements were -0.118%, -0.220%, and
  +0.057%. Guardrails and mechanism diagnostics passed, but the 2/3 queue-win gate
  failed. H11 confirmation was not launched and remains unauthorized.
- Added H11 to the evidence registry. It now contains eleven completed hypotheses,
  no confirmed success, and no pending confirmation.

## 2026-08-31: H12 centralized-critic hypothesis selected and frozen

- Selected `Shared-CentralizedCritic-PPO` against the exact `Shared-PPO-LC`
  baseline. H12 tests whether H4's local critic lacks synchronized network-load
  context while preserving the deployed actor exactly.
- Froze `g^t` as the elementwise mean of all 16 linked local state vectors at the
  same rollout index. Only the candidate critic receives `[s_i^t, g^t]`; added
  global columns initialize to zero, and the actor receives local state only.
- Froze smoke seed 231, screening seeds 231/232/233, confirmation seeds
  241/242/243, the 50/200ep protocol, 2/3 queue gate, one-percent guardrails, and
  independent 10% confirmation rule. No behavior, attention, graph, recurrence,
  route, reward, or action change is authorized.
- Protocol SHA-256 is
  `D2F8BC90CA442C9A0215F8CF45849367E632F4040CE2B2648A49F2CD344A35EF`.
  H12 is not implemented or authorized to run; implementation and all entry gates
  are the next task.

## 2026-08-31: H12 implementation frozen and static entry audit passed

- Implemented a training-only centralized critic with the frozen synchronized
  elementwise global-mean state. The H4 actor remains local-only and unchanged;
  action, reward, OD, route paths, behavior input, and test-time interface remain
  unchanged.
- Reused the H4 local critic modules and added only zero-initialized global-context
  input columns. Current and next contexts are formed separately, with per-agent
  GAE before pooled PPO optimization.
- Added six configs, paired smoke/screen/confirmation job matrices, runtime
  mechanism diagnostics, a smoke entry gate, a complete frozen analyzer, and an
  implementation SHA-256 manifest before any H12 runtime result.
- H12 unit/config/decision tests passed 11/11. The static pre-run auditor passed
  214/214 checks, including the frozen protocol and route/network hashes, actor
  isolation, synchronized aggregation, job uniqueness, authorization controls,
  and signal-only boundaries.
- Authorized only the paired seed-231 one-episode, 300-step smoke at
  max_parallel=1. Smoke effectiveness will not be compared. The 50ep screening
  and 200ep confirmation remain unauthorized.

## 2026-08-31: H12 smoke passed the frozen entry gate

- The sequential paired smoke completed both seed-231 runs to episode 1 with
  exit code zero and no harmful error. The status file records
  `COMPLETED=2`, `FAILED=0`; no smoke effectiveness comparison was made.
- The entry gate passed all 29 checks. One synchronized global-context snapshot
  covered all 16 intersections with rollout length 16 and feature dimension 12;
  it was finite, nonconstant, read-only, and used the frozen elementwise mean.
- The critic global-column norm reached 0.165200084 and the measured value shift
  was 0.024405360. Diagnostics confirmed local-only actor input and
  global-context critic input, while the baseline remained isolated.
- The post-smoke hash/static audit still passed 214/214 checks. A combined
  H4/H10/H11/H12 regression run passed 45/45 tests.
- Authorized the complete paired H12 50ep screen on seeds 231/232/233 at
  max_parallel=2. Confirmation seeds 241/242/243 remain unauthorized.

## 2026-08-31: H12 50ep screening launched

- Launched all six frozen paired screening jobs on seeds 231/232/233 at
  max_parallel=2. Initial status is `COMPLETED=0`, `RUNNING=2`,
  `PENDING=4`, `FAILED=0`; the first two workers are Shared-PPO-LC seeds
  231 and 232 under one controller.
- Initial logs contain the fixed-route, signal-only, Scheme A reward, signal-phase
  action, no-behavior-input, and disabled route-guidance/reroute/dynamic-assignment
  markers. The harmful-error scan has zero matches.
- WSL available memory is about 16.6 GB with zero swap use; GPU memory is about
  2.19/16.30 GB. Parallelism remains at the frozen value two.
- No partial effectiveness metric was inspected. Confirmation remains
  unauthorized until all six jobs finish and the frozen analyzer passes.

## 2026-08-31: H12 screening health checkpoint 1

- Both initial Shared-PPO-LC runs (seeds 231 and 232) completed normally.
  Current status is `COMPLETED=2`, `RUNNING=2`, `PENDING=2`,
  `FAILED=0`.
- The unique controller acquired Shared-PPO-LC seed 233 and
  Shared-CentralizedCritic-PPO seed 231. No duplicate worker or status claim was
  observed.
- Harmful-error scans remained empty, WSL swap use remained zero, and no partial
  effectiveness comparison was inspected.

## 2026-08-31: H12 screening health checkpoint 2

- Shared-CentralizedCritic-PPO seed 231 completed normally. Status is now
  `COMPLETED=3`, `RUNNING=2`, `PENDING=1`, `FAILED=0`.
- The active jobs are Shared-PPO-LC seed 233 at episode 47 and
  Shared-CentralizedCritic-PPO seed 232 at episode 2. The final pending job is
  candidate seed 233.
- Candidate seed 231 emitted synchronized, finite, nonconstant 16-intersection
  context snapshots and nonzero learned critic global columns while keeping the
  actor local-only. Harmful-error scans remain empty.
- No partial effectiveness metric was inspected; confirmation remains
  unauthorized.

## 2026-08-31: H12 screening health checkpoint 3

- Shared-PPO-LC seed 233 completed normally, so all three baseline runs and
  candidate seed 231 are complete. Status is `COMPLETED=4`, `RUNNING=2`,
  `PENDING=0`, `FAILED=0`.
- The final two active jobs are Shared-CentralizedCritic-PPO seeds 232 and 233.
  The unique controller has no remaining job to claim.
- Logs remain free of harmful runtime errors. No partial effectiveness metric
  was inspected, and confirmation remains unauthorized.

## 2026-08-31: H12 screening health checkpoint 4

- Shared-CentralizedCritic-PPO seed 232 completed normally. Current status is
  `COMPLETED=5`, `RUNNING=1`, `PENDING=0`, `FAILED=0`.
- Only candidate seed 233 remains active, at episode 37. Its process and log are
  current, harmful-error scanning remains empty, available WSL memory is about
  17.1 GB, and swap use is zero.
- No partial effectiveness metric was inspected. The frozen analyzer remains
  deferred until the final run completes.

## 2026-08-31: H12 screening completed and advanced to confirmation

- The frozen H12 screen completed `COMPLETED=6`, `RUNNING=0`,
  `PENDING=0`, `FAILED=0`; all workers and the controller exited normally.
  Harmful-error scanning found no traceback, Killed event, TypeError, CUDA/OOM,
  or phase/observation/action/reward/behavior-data error.
- Re-ran the implementation/static auditor after completion; all 214 checks
  passed. The frozen analyzer was then run once on the complete six-run batch.
- Paired queue improvements were +1.404% for seed 231, +0.335% for seed 232,
  and -1.345% for seed 233, giving 2/3 queue wins and +0.131% mean queue
  improvement.
- Mean travel-time, delay, and throughput improvements were +0.080%, +0.919%,
  and -0.090%. Guardrails, mechanism diagnostics, actor/baseline isolation, and
  runtime boundaries all passed.
- H12 passes the frozen screening gate but not the aspirational 10% target. The
  result is retained as screening-only evidence. The untouched confirmation
  seeds 241/242/243 are now authorized for the frozen 200ep independent test.

## 2026-08-31: H12 independent 200ep confirmation launched

- After a fresh 214/214 static audit and clean resource check, launched all six
  frozen paired confirmation runs on unseen seeds 241/242/243 at
  max_parallel=2.
- Initial status is `COMPLETED=0`, `RUNNING=2`, `PENDING=4`,
  `FAILED=0`; Shared-PPO-LC seeds 241 and 242 are active under one controller.
- Initial harmful-error scanning is empty. WSL available memory was about
  18.9 GB with zero swap use, and GPU memory was about 1.69/16.30 GB.
- Updated the evidence registry to twelve hypotheses. H12 is the sole
  `CONFIRMATION_RUNNING` entry and partial confirmation metrics remain excluded
  from ranking and interpretation.

## 2026-08-31: H12 confirmation controller interruption recovered

- Shared-PPO-LC seeds 241 and 242 completed 200/200 normally before the original
  controller session ended. The next two status rows remained `RUNNING` at
  episodes 10 and 12, but no matching controller or `run.py` process existed
  and both logs had stopped advancing.
- Preserved the complete status snapshot under
  `recovery_backup_20260831_161455`, retained the interrupted logs, and changed
  only the two stale status rows to `PENDING_RETRY`. No completed run was
  touched and no partial effectiveness result was inspected.
- Restarted the frozen confirmation runner with `--resume --max_parallel 2`.
  It skipped the two completed baselines and reacquired Shared-PPO-LC seed 243
  plus Shared-CentralizedCritic-PPO seed 241 under one new controller.
- Current status is `COMPLETED=2`, `RUNNING=2`, `PENDING=2`,
  `FAILED=0`. Fixed OD, route paths, action, reward, seeds, metrics, and the
  independent confirmation threshold remain unchanged.

## 2026-08-31: H12 confirmation recovery health checkpoint 1

- The recovered Shared-PPO-LC seed 243 and
  Shared-CentralizedCritic-PPO seed 241 runs are active at episodes 185/200 and
  189/200. Status remains `COMPLETED=2`, `RUNNING=2`, `PENDING=2`,
  `FAILED=0`.
- The controller and both worker PIDs match the status file. Logs are current
  and contain no harmful runtime error.
- WSL available memory is about 15.3 GB, swap use is zero, and GPU memory is
  about 2.43/16.30 GB. No partial confirmation metric was inspected.

## 2026-08-31: H12 confirmation recovery health checkpoint 2

- The recovered Shared-PPO-LC seed 243 and Shared-CentralizedCritic-PPO seed
  241 runs completed normally. The controller then acquired the final candidate
  pair, Shared-CentralizedCritic-PPO seeds 242 and 243.
- Current status is `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
  The controller and both worker processes match the status file; no duplicate
  claim or residual stale row is present.
- Harmful-error scanning remains empty. Fixed OD, route paths, signal-only
  actions, reward, seeds, and frozen confirmation criteria are unchanged. No
  partial paired effectiveness metric was inspected.

## 2026-08-31: H12 independent confirmation completed and rejected

- The frozen H12 status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`,
  `FAILED=0`; no H12 controller or worker process remained. Harmful-error scan
  count is zero, and the post-run static audit passes 214/214 checks.
- Ran the frozen confirmation analyzer once after all paired runs completed.
  Shared-CentralizedCritic-PPO lost queue on seeds 241, 242, and 243. Mean
  paired improvements are -1.496% queue, -0.071% travel time, -1.157% delay,
  and +0.026% throughput.
- Mechanism diagnostics pass: every candidate seed used finite nonconstant
  context from all 16 intersections, learned nonzero global critic columns, kept
  the actor local-only, and retained baseline isolation. The result therefore
  cannot be dismissed as a silent implementation bypass.
- The frozen guardrails and confirmation gate fail. H12 is retained as an
  independent negative result, and the evidence registry was rebuilt with no
  confirmed-success candidate and no pending confirmation.

## 2026-08-31: H13 topology-local neighborhood context selected

- Selected `Shared-LocalNeighbor-PPO` against the exact H4 `Shared-PPO-LC`
  baseline. H13 tests whether synchronized one-hop physical-neighbor context in
  both actor and critic is more actionable than H12's global critic-only mean.
- The intervention is frozen as a degree-normalized one-hop mean with zero-
  initialized actor/critic context columns. Reward, action, OD, route paths,
  PPO objective, formal optimizer schedule, and evaluation metrics remain fixed.
- Smoke seed 251, screen seeds 251/252/253, and independent confirmation seeds
  261/262/263 are frozen. Protocol and selection notes were written before
  implementation. H13 remains unimplemented and no runtime stage is authorized.

## 2026-08-31: H13 implementation and static audit completed

- Added the candidate-only synchronized action-time neighborhood-context hook,
  strict physical adjacency validation, shared local-neighbor PPO agent, frozen
  smoke/screen/confirmation configs, resumable runner, entry gate, complete
  analyzer, and implementation manifest.
- The topology probe found 16 linked intersections and 24 undirected one-hop
  links with no isolated node. Actor and critic reuse H4 local modules and add
  zero-initialized neighbor columns; current and next context remain separate.
- The combined H4/H10/H11/H12/H13 and analyzer/registry suite passes 59/59.
  The H13 pre-run audit passes 237/237 checks, including source/config hashes,
  exact initial baseline equality, learnable context columns, baseline isolation,
  fixed roadnet/route hashes, frozen seeds, and signal-only boundaries.
- The frozen analyzer SHA-256 is
  `A622C0A489BB0A4E409A596F212917AAD08145845351DBDC1D07C4440509068F`.
  Only the paired seed-251 smoke is authorized; no effectiveness comparison is
  permitted at this integration stage.

## 2026-08-31: H13 paired smoke and entry gate passed

- The seed-251 baseline/candidate smoke completed `2/2` at one episode and 300
  train/test steps. No failed run, process residue, harmful error, route change,
  or signal-control boundary violation was observed.
- The frozen entry gate passes 34/34 checks with `effectiveness_compared=false`.
  It observed seven finite nonconstant context snapshots across 16 intersections,
  a stable 24-edge undirected topology, degree range 2-4, and zero action/rollout
  context consistency error.
- Candidate actor/critic neighbor-column norms became 0.081230439/0.138954431,
  with nonzero logit/value shifts of 0.002642639/0.013822855. Baseline isolation
  and read-only context construction passed.
- The post-smoke static audit remains 237/237 PASS. Frozen H13 screening seeds
  251/252/253 are authorized at `max_parallel=2`; confirmation remains locked.

## 2026-08-31: H13 frozen 50ep screening launched

- Launched all six paired baseline/candidate runs on frozen seeds 251/252/253
  with one controller and `max_parallel=2`. Initial status is `COMPLETED=0`,
  `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- The active jobs are Shared-PPO-LC seeds 251 and 252. Both logs confirm the
  frozen route file, fixed OD, signal-phase-only action, Scheme A reward, disabled
  behavior input, and disabled guidance/rerouting/dynamic assignment.
- Initial harmful-error count is zero. WSL available memory is about 16.7 GB,
  swap use is zero, and GPU memory is about 2.34/16.30 GB.
- No partial effectiveness metric is inspected. The frozen analyzer remains
  deferred until all six screening runs complete; confirmation stays unauthorized.

## 2026-09-01: H13 screening completed and rejected

- Status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`, `FAILED=0`;
  no controller or worker remained. All runs reached episode 50 with final test
  metrics, and the post-run static audit passes 237/237.
- The frozen analyzer was run once after completion. Queue improved only in seed
  252; paired queue changes for 251/252/253 were -2.781%, +0.300%, and -1.158%.
  Mean changes were -1.213% queue, -0.147% travel time, -1.662% delay, and
  +0.053% throughput.
- Mechanism, baseline isolation, and signal-only boundaries passed. The frozen
  analyzer reported three harmful matches because `action.*error` matched its own
  normal `action_rollout_context_max_abs_error=0` field. A separate literal audit
  confirms zero actual harmful errors. The frozen analyzer and its output remain
  unmodified; the false-positive note is preserved in `post_analysis_audit.md`.
- H13 fails independently of that false positive: queue wins are 1/3 and the
  delay guardrail fails. H13 is rejected and confirmation remains unauthorized.
- The evidence registry now contains 13 hypotheses and no confirmed success.

## 2026-09-01: H14 causal recurrent memory selected

- Selected `Shared-Recurrent-PPO` against exact H4 `Shared-PPO-LC`. H14 tests a
  learned causal local-history summary after one-step temporal delta and concurrent
  global/local spatial context failed their frozen gates.
- Froze separate actor/critic one-layer GRUs of width 32, zero-initialized residual
  heads, per-intersection hidden states, episode reset, and contiguous 16-step
  recurrent training sequences. No sequence may cross an episode or intersection.
- Fixed OD, route paths, Scheme A reward, signal-phase action, PPO objective,
  formal optimizer schedule, and metrics remain unchanged. Behavior, graph,
  route, future-state, return, and outcome inputs are disabled.
- Smoke seed 271, screen seeds 271/272/273, and confirmation seeds 281/282/283
  are frozen before implementation. Protocol SHA-256 is
  `AA7594D19D697A4E9EAF29FDF042C4C015676081FB60B97BE9E387B336839355`.
  H14 remains unimplemented and all runtime stages are unauthorized.

## 2026-09-01: H14 implementation and static audit completed

- Added the candidate-only causal recurrent PPO agent, six frozen experiment
  configurations and aliases, resumable smoke/screen/confirmation runner,
  complete analyzer, mechanism-only entry gate, and frozen implementation
  manifest before observing any H14 runtime output.
- Actor and critic each use a one-layer GRU of width 32 and a zero-initialized
  bias-free residual head. Unit tests verify exact initial H4 output equality,
  learnable recurrent gradients, complete 16-step sequence partitioning, and
  no episode-boundary crossing.
- The H14 test suite passes 13/13 and the pre-run audit passes 221/221 checks,
  including protocol/config/source hashes, fixed roadnet/route hashes, frozen
  seeds, unchanged formal update interval, and signal-only boundaries.
- Analyzer SHA-256 is
  `E595DAC473AFA869B05703880807152F64003C9FA48B2C274F10AB7A53CBD1E2`.
  This authorizes only the seed-271 paired one-episode 300-step smoke at
  `max_parallel=1`; smoke effectiveness will not be compared.

## 2026-09-01: H14 paired smoke and entry gate passed

- The frozen seed-271 baseline/candidate smoke completed 2/2 at one episode and
  300 train/test steps with no failure, residual process, harmful runtime error,
  or fixed-route signal-only boundary violation.
- The unchanged mechanism-only entry gate passes 35/35 checks with
  `effectiveness_compared=false`. It records 112 snapshots from all 16
  intersections, finite nonconstant per-intersection hidden states, episode
  resets, exact action/rollout hidden consistency, and no sequence crossover.
- Actor/critic recurrent residual norms reached 0.023911465/0.019240670;
  logit/value shifts were nonzero. Baseline isolation passed, and the post-smoke
  static audit remains 221/221.
- Frozen H14 screening seeds 271/272/273 are authorized at `max_parallel=2`.
  Confirmation seeds 281/282/283 remain locked until the complete screening gate.

## 2026-09-01: H14 frozen 50ep screening launched

- Launched all six paired baseline/candidate runs on frozen seeds 271/272/273
  with one controller and `max_parallel=2`. Initial status is `COMPLETED=0`,
  `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- Active jobs are Shared-PPO-LC seeds 271 and 272. Process IDs match the status
  file; available WSL memory is about 16.6 GB, swap use is zero, and no duplicate
  controller or worker is present.
- Fixed OD, route paths, Scheme A reward, signal-phase actions, disabled behavior
  input, and the frozen analyzer remain unchanged. No partial effectiveness
  metric will be inspected before all six screening runs complete.

## 2026-09-01: H14 screening health checkpoint

- Status advanced to `COMPLETED=5`, `RUNNING=1`, `PENDING=0`, `FAILED=0`.
  The sole active job is Shared-Recurrent-PPO seed 273, around episode 26/50.
- One controller and one worker match the status file. WSL available memory is
  about 17.0 GB, swap use is zero, the log is advancing, and the literal harmful
  runtime scan is empty.
- Recurrent snapshots remain finite and nonconstant with episode resets and
  per-intersection isolation. No partial paired metrics were inspected; the
  frozen analyzer remains deferred until all six runs complete.

## 2026-09-01: H14 screening completed and rejected

- Status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`, `FAILED=0`; no H14
  controller or worker remained. All runs reached episode 50 with final test
  metrics, literal harmful-error count zero, and post-run static audit 221/221.
- The frozen analyzer was run only after batch completion. Queue improved only
  on seed 272; paired queue changes for 271/272/273 were -0.460%, +0.056%, and
  -2.330%. Mean changes were -0.911% queue, -0.175% travel time, -0.104% delay,
  and -0.098% throughput.
- Recurrent mechanism diagnostics, baseline isolation, fixed-route markers, and
  signal-only boundaries all passed. H14 therefore fails as an active mechanism,
  not because the implementation was bypassed.
- The frozen screening gate fails on 1/3 queue wins. H14 is retained as a
  negative result; confirmation seeds 281/282/283 remain unauthorized.

## 2026-09-01: H15 partial parameter sharing selected

- Rebuilt the evidence registry after H14: it now contains 14 hypotheses, no
  confirmed-success candidate, and no pending independent confirmation.
- Selected `Shared-PPO-LocalAdapters` against the exact H4 `Shared-PPO-LC`
  baseline. The candidate keeps the shared trunks and pooled PPO update but adds
  one zero-initialized rank-4 actor/critic residual adapter per intersection.
- Literature and repository evidence both motivate testing the bias-capacity
  tradeoff of complete sharing. The intervention is deliberately separate from
  behavior conditioning, graph context, recurrence, reward, action, OD, and route
  changes.
- Froze smoke seed 291, screening seeds 291/292/293, confirmation seeds
  301/302/303, one-percent guardrails, and the unchanged aspirational 10% queue
  threshold before implementation. H15 is not implemented or authorized to run.

## 2026-09-01: H15 implementation and static audit completed

- Added the partial-sharing PPO agent, six frozen experiment configurations and
  aliases, resumable runner, frozen analyzer, mechanism-only entry gate, tests,
  and implementation manifest before any H15 runtime output.
- Candidate and H4 baseline logits/values are exactly equal at initialization.
  Shared parameters are deduplicated in the optimizer, local adapter routing is
  intersection-consistent, and both actor/critic local branches receive gradients.
- H15 tests pass 15/15; the broader H4-H15 and registry regression suite passes
  139/139. Static pre-run audit passes 231/231 with unchanged fixed OD, route
  hashes, Scheme A reward, signal actions, and disabled behavior/route mechanisms.
- Frozen analyzer SHA-256 is
  `DE7D612638D7614BC4E95629BB3B7BE3F12A44C2B2B93CBDEE80E481CF397C67`.
  Only the seed-291 paired smoke is authorized; effectiveness will not be compared.

## 2026-09-01: H15 paired smoke and entry gate passed

- The frozen seed-291 smoke completed baseline and candidate 2/2 at one episode
  and 300 train/test steps. No failed run, harmful error, process residue, route
  change, or signal-control boundary violation was observed.
- The mechanism-only entry gate passes 33/33 with
  `effectiveness_compared=false`. It confirms 16 distinct finite actor/critic
  adapter pairs, shared H4 trunks, rank 4, read-only local observations, and exact
  action/probability/remember/training adapter-index consistency.
- All actor and critic output projections opened from zero and produced nonzero
  logit/value corrections. H4 baseline logs contain no H15 marker, and the frozen
  static audit remains 231/231 PASS.
- Frozen 50ep screening seeds 291/292/293 are now authorized at max_parallel=2.
  Confirmation seeds 301/302/303 remain locked.

## 2026-09-01: H15 frozen 50ep screening launched

- Launched all six paired baseline/candidate runs on frozen seeds 291/292/293
  with one controller and `max_parallel=2`. Initial status is `COMPLETED=0`,
  `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- The active jobs are the exact H4 `Shared-PPO-LC` baseline on seeds 291 and
  292. Their logs confirm fixed OD, the frozen route file, signal-phase-only
  actions, Scheme A reward, disabled behavior input, and disabled guidance,
  rerouting, and dynamic assignment.
- One controller and two workers match the status file. Available WSL memory is
  about 16.6 GB, swap use is zero, and GPU memory is about 2.34/16.30 GB.
- The literal harmful-runtime scan is empty. No partial effectiveness metric is
  inspected; the frozen analyzer remains deferred until all six runs complete,
  and independent confirmation remains unauthorized.

## 2026-09-01: H15 screening completed and rejected

- Status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`, `FAILED=0`; no H15
  controller or worker remained. Every run reached episode 50 with final test
  metrics, literal harmful-error count zero, and post-run static audit 231/231.
- Ran the frozen analyzer only after the complete paired batch. The candidate
  lost queue on seeds 291, 292, and 293. Mean paired changes were -0.811% queue,
  -0.072% travel time, -0.310% delay, and -0.075% throughput.
- All local-adapter mechanism checks and baseline isolation passed. H15 therefore
  fails as an active mechanism rather than because it was bypassed.
- The preregistered 2/3 screening gate fails. H15 is retained as a negative result,
  confirmation seeds 301/302/303 remain unauthorized, and the evidence registry
  was rebuilt with all 15 completed hypotheses.

## 2026-09-01: H16 intersection-specific critic heads selected

- Selected `Shared-PPO-LocalCriticHeads` against the exact H4 `Shared-PPO-LC`
  baseline. The actor remains exactly shared; only the scalar critic output is
  copied into one trainable head per intersection on a shared critic trunk.
- H16 follows directly from H15: actor-and-critic local adapters were harmful,
  so the new hypothesis removes actor personalization and isolates whether
  intersection-specific value estimation improves the pooled shared-policy update.
- Froze smoke seed 311, screen seeds 311/312/313, confirmation seeds 321/322/323,
  the one-percent guardrails, and the unchanged aspirational 10% queue threshold.
  Reward, action, OD, route paths, metrics, PPO objective, and global pooled
  advantage normalization remain unchanged.
- Protocol SHA-256 is
  `2477CC06C37CE75CC6EB710E4AC059A896C1112834A6AF291C56A6BDFE2F9A23`.
  H16 is unimplemented and no runtime stage is authorized.

## 2026-09-01: H16 implementation and static audit completed

- Added the local-critic-head PPO agent, frozen smoke/screen/confirmation
  configurations, resumable runner, complete-batch analyzer, mechanism-only
  entry gate, static auditor, tests, and implementation manifest.
- The exact H4 actor and critic trunk are preserved. Sixteen scalar critic heads
  are copied from the H4 value output and routed only by internal intersection
  rank; observations, actions, rewards, OD, routes, PPO clipping, per-agent GAE,
  and pooled global advantage normalization are unchanged.
- H16 tests pass 14/14 and the broad H4-H16 regression plus registry suite passes
  162/162. The frozen static audit passes 240/240.
- Frozen analyzer SHA-256 is
  `D3C57DB11EB4F7F39478FC6439A104F7EDB15C60A5FC51C4A026B884D28F6FD6`;
  implementation-manifest SHA-256 is
  `CEF1964D9761A67394C565C8A085FD7899F329FFE92B8FB081A0301B0143579C`.
  Only the seed-311 paired mechanism smoke is authorized at max_parallel=1.

## 2026-09-01: H16 paired mechanism smoke passed

- The frozen seed-311 smoke completed baseline and candidate 2/2 at one episode
  and 300 train/test steps. No failure, harmful error, residual H16 process,
  route change, or signal-only boundary violation was observed.
- The mechanism-only entry gate passes 31/31 with
  `effectiveness_compared=false`. It confirms 16 finite, distinctly routed local
  scalar critic heads on the unchanged shared H4 actor and critic trunk.
- All heads moved from their copied H4 initialization; minimum/mean parameter
  changes were 0.032377/0.038187 and inter-head divergence was 0.010032. The H4
  baseline remained isolated and the static audit remains 240/240 PASS.
- Frozen screening seeds 311/312/313 are authorized at max_parallel=2.
  Independent confirmation seeds 321/322/323 remain locked.

## 2026-09-01: H16 frozen 50ep screening launched

- Launched all six paired baseline/candidate runs on frozen seeds 311/312/313
  with one controller and `max_parallel=2`. Initial status is `COMPLETED=0`,
  `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- Active jobs are the exact H4 `Shared-PPO-LC` baseline on seeds 311 and 312.
  Startup logs confirm fixed OD, the frozen route file, signal-phase-only actions,
  Scheme A reward, disabled behavior input, and disabled guidance, rerouting, and
  dynamic assignment.
- One controller and two workers match the status file; the literal harmful-error
  scan is empty. The frozen complete-batch analyzer remains deferred, no partial
  effectiveness metric is inspected, and confirmation remains unauthorized.

## 2026-09-01: H16 screening health checkpoint

- Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`, `FAILED=0`.
  Active jobs are the H4 baseline seed 313 at approximately episode 7/50 and the
  H16 candidate seed 311 at approximately episode 3/50.
- One controller and two workers match the status table. Logs were updated within
  the last minute; available WSL memory was about 15.2 GB, swap use was zero, and
  GPU memory was about 2.41/16.30 GB.
- H16 diagnostics show finite nonzero updates for all 16 local value heads with
  zero routing-consistency errors. The literal harmful-runtime scan remains empty.
- No partial paired effectiveness result was inspected. Analysis and any decision
  about confirmation remain deferred until all six frozen runs complete.

## 2026-09-01: H16 screening worker handoff verified

- The H4 baseline seed 313 completed episode 50 and exited normally. Status
  advanced to `COMPLETED=3`, `RUNNING=2`, `PENDING=1`, `FAILED=0`.
- The same unique controller claimed exactly one next frozen run: H16 candidate
  seed 312. Process counts remain one controller and two workers, with no duplicate
  claim or stale RUNNING row.
- The new run startup markers confirm fixed OD and route path, signal-phase-only
  actions, Scheme A reward, 16 local critic heads, disabled behavior input, and
  disabled guidance, rerouting, and dynamic assignment.
- The literal harmful-error scan remains empty. No partial paired effectiveness
  result was inspected and confirmation remains unauthorized.

## 2026-09-01: H16 final screening worker handoff verified

- H16 candidate seed 311 completed episode 50 and exited normally. Status advanced
  to `COMPLETED=4`, `RUNNING=2`, `PENDING=0`, `FAILED=0`.
- The unique controller claimed exactly the final frozen run, H16 candidate seed
  313. Candidate seeds 312 and 313 are now the only workers; no duplicate claim,
  pending row, or stale process exists.
- Seed 313 startup markers confirm fixed OD and route path, signal-phase-only
  actions, Scheme A reward, 16 local critic heads, disabled behavior input, and
  disabled guidance, rerouting, and dynamic assignment.
- The harmful-error scan remains empty. Complete-batch analysis is still deferred
  until both remaining runs finish; confirmation remains unauthorized.

## 2026-09-01: H16 screening completed and advanced

- Status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`, `FAILED=0`; no H16
  controller or worker remained. All runs reached episode 50 with final test
  metrics, literal harmful-error count zero, and post-run static audit 240/240.
- Verified the frozen analyzer SHA-256
  `D3C57DB11EB4F7F39478FC6439A104F7EDB15C60A5FC51C4A026B884D28F6FD6`
  before running it on the complete batch.
- Queue improved on seeds 311 and 312 and declined on seed 313. Paired queue
  changes were +0.650%, +0.496%, and -0.271%; mean changes were +0.292% queue,
  +0.055% travel time, +0.371% delay, and effectively 0.000% throughput.
- Local-head mechanism diagnostics, baseline isolation, fixed-route markers, and
  signal-only boundaries all passed. H16 passes the preregistered 2/3 screening
  gate but not the 10% target.
- Only untouched 200-episode confirmation seeds 321/322/323 are now authorized.
  Confirmation results must remain unanalyzed until the full six-run batch ends.

## 2026-09-01: H16 frozen independent confirmation launched

- Launched all six frozen 200-episode baseline/candidate runs on untouched seeds
  321/322/323 with one controller and `max_parallel=2`. Initial status is
  `COMPLETED=0`, `RUNNING=2`, `PENDING=4`, `FAILED=0`.
- Active jobs are exact H4 `Shared-PPO-LC` baselines on seeds 321 and 322. Their
  startup logs confirm fixed OD, the frozen route file, signal-phase-only actions,
  Scheme A reward, disabled behavior input, and disabled guidance, rerouting, and
  dynamic assignment.
- Static audit remains 240/240 PASS and the frozen analyzer hash is unchanged.
  The evidence registry contains H1-H16 and records H16 as the sole
  `CONFIRMATION_RUNNING` candidate.
- No partial confirmation effectiveness metric will be inspected. Analysis waits
  for all six runs; no new hypothesis is selected while confirmation is active.

## 2026-09-02: H16 confirmation first worker handoff verified

- Exact H4 baseline seeds 321 and 322 completed all 200 episodes and exited
  normally. Status advanced to `COMPLETED=2`, `RUNNING=2`, `PENDING=2`,
  `FAILED=0`.
- The unique controller claimed baseline seed 323 and H16 candidate seed 321.
  At the 03:21 health check they had reached episodes 181 and 155,
  respectively; process counts match the status file with no duplicate claim or
  stale RUNNING row.
- Current logs retain fixed OD and route path, signal-phase-only actions, Scheme
  A reward, disabled behavior input, and disabled guidance, rerouting, and
  dynamic assignment. The literal harmful-error scan remains empty.
- Available WSL memory was 15178 MB, swap use was 0 MB, and GPU memory was
  2298/16303 MB. No partial paired effectiveness result was inspected; the
  frozen analyzer remains deferred until all six runs finish.

## 2026-09-02: H16 independent confirmation completed and rejected

- Status reached `COMPLETED=6`, `RUNNING=0`, `PENDING=0`, `FAILED=0`; no H16
  controller or worker remained. Every run reached episode 200, emitted final
  test metrics, preserved the frozen route/signal-only markers, and had zero
  literal harmful-error matches.
- The post-run H16 audit passed 240/240 checks. The frozen analyzer SHA-256 was
  verified as
  `D3C57DB11EB4F7F39478FC6439A104F7EDB15C60A5FC51C4A026B884D28F6FD6`
  before complete-batch analysis.
- Queue improved on confirmation seeds 321 and 323 and declined on seed 322.
  Changes were +0.227%, -0.775%, and +1.237%; mean changes were +0.230% queue,
  -0.039% travel time, +0.462% delay, and +0.057% throughput.
- Guardrails, local-head diagnostics, baseline isolation, and runtime boundaries
  passed, but the frozen 10% confirmation target did not. H16 is rejected under
  the preregistered rule and all runs remain in the evidence registry.

## 2026-09-02: Outer-loop review selected and froze H17

- Reviewed the complete H4-H16 trajectory. Generic state expansion, global
  behavior fusion, critic capacity, neighborhood context, recurrence, local
  adapters, and local critic heads have not yielded a large independently
  confirmed effect. No post-result scale, width, seed, or threshold retune is
  authorized.
- Selected H17 `phase_conditioned_behavior_service`: a controlled upper-bound
  test of current Calm/Neutral/Aggressive counts grouped by the lanes served by
  each valid phase. It directly tests action alignment left unresolved by H9
  and H10.
- Frozen screening seeds 331/332/333, untouched confirmation seeds 341/342/343,
  50/200 episodes, 3,600 train/test steps, max_parallel=2, the paired queue gate,
  one-percent guardrails, mechanism diagnostics, and the independent 10% target.
- H17 is not implemented or launched. Entry audits, tests, probe, paired smoke,
  and a frozen analyzer must pass first.

## 2026-09-02: H17 implementation frozen and paired smoke authorized

- Added the current-step, read-only phase-vType provider and the frozen shared
  zero-initialized actor-logit residual. No world, trainer, route, demand,
  reward, action, or vehicle-profile file was changed.
- Added the paired smoke/screen/confirmation runner, complete-batch-only frozen
  analyzer, static audit, entry-gate evaluator, six configuration pairs, and
  focused provider/model/runner/analyzer tests.
- H17 focused tests pass 17/17 and the broader H4-H17/evidence suite passes
  181/181. Static audit passes 220/220 with the frozen route, roadnet, vType,
  profile, protocol, analyzer, and implementation hashes.
- Frozen analyzer SHA-256 is
  `2FB66506A4A5C016399FE99BD134B89B60B3D1A56B1434EEEB13CD3BCF4C4CE8`.
  Only the two seed-331 smoke runs at 1 episode and 300 train/test steps are now
  authorized at max_parallel=1. Screening remains locked until the mechanism
  and paired-smoke gate passes; smoke effectiveness must not be compared.

## 2026-09-02: H17 telemetry correction and mechanism gate passed

- The first 2/2 smoke execution was healthy but its periodic provider logger
  emitted only query-1 snapshots. The actual update diagnostic already recorded
  16/16 observed intersections, 16/16 nonconstant action tensors, all three
  labels, and a nonzero residual. Because temporal/spatial details were absent,
  the preregistered entry gate correctly failed and screening was not launched.
- Preserved that run and all outputs as
  `dbh_redesign_h17_smoke_v1_telemetry_failed_20260902_1013`. Added only aggregate
  provider telemetry fields; no algorithm, input feature, scale, seed, gate,
  simulator boundary, or evaluation rule changed. No smoke effectiveness result
  was compared or used.
- Re-froze implementation/analyzer hashes and reran the same paired seed-331
  mechanism smoke. It completed 2/2 with no harmful errors; the entry gate then
  passed 26/26, static audit remained 220/220, and broad regression passed
  182/182.
- Current frozen analyzer SHA-256 is
  `B850CF512AD370F51E668D5BD7D20AF967801B10B8C3A533667F8AB9332CB46F`.
  Only H17 50ep screening seeds 331/332/333 are authorized at max_parallel=2.
  Confirmation seeds 341/342/343 remain locked.

## 2026-09-05: User-requested progress and publication evidence review

- Read research state, findings, logs, candidate ledger, original stage summaries,
  H17 entry gate, and original final-test outputs. Used the transport-paper-review
  workflow and checked the journal's official scope; no acceptance guarantee.
- Observed Ubuntu-20.04 Stopped and no native experiment worker. H17 screening
  status and directory are absent despite the completed smoke entry gate.
  No training was started by this review; frozen seeds and thresholds are intact.
- Counted 90 completed screening runs and 30 completed independent confirmation
  runs for H1-H16, excluding smoke. All five independent confirmation hypotheses
  fail the full frozen success rule. The largest recorded confirmed directional
  queue gain is H6 +1.523941% relative to its own Shared-PPO-LC control.
- Identified a publication-blocking endpoint mismatch: 7F parses episode-200
  training metrics, whereas the 7E logs also contain later Final test metrics.
  Checked all 18 originals; every old summary tuple differs from the Final line.
  The 7G-D real_observed reuse inherits this mismatch. Original files are
  preserved; no silent replacement or rewritten historical conclusion occurred.
- Audited 30/30 H4/H5/H6/H12/H16 independent confirmation summary rows against
  Final log metrics with episode-200 checks; these match. Current optimization
  evidence must remain distinct from the contaminated old 7F reuse chain.
- Added a review report and persistent warning. Recommended next work is a
  versioned test-endpoint repair and downstream audit without retraining, then
  an evidence-based decision on the still-unexecuted H17 screening.

## 2026-09-05: User-requested H18 design, implementation and bounded smoke

- User direction: redesign behavior-aware model/algorithm after disappointing
  effects. AI decision: introduce a separately supervised, action-wise net-queue
  predictor and bounded policy bias, with count-only and shuffled-label controls.
  Ten percent remains an evaluation aspiration, never a result to manufacture.
- Read state/findings/logs, H4/H17 implementations, simulator interfaces and
  configurations. Consulted primary auxiliary-learning/phase-competition sources;
  literature notes explicitly do not claim traffic effectiveness or novelty.
- Added isolated H18 agent, read-only provider, four inherited smoke configs plus
  wrappers, smoke launcher, artifact audit, protocol and tests. No original
  algorithm/trainer/world/reward/action/route/vType file changed. H17 hashes intact.
- First pytest invocation found pytest absent. Used unittest without installing
  dependencies: initial 23 focused tests passed. Added path/endpoint/optimizer-state
  regression cases; final H18 coverage is 26 tests and broad DBH selection 224 tests,
  all passed. Existing loader and tensor warnings are not reported as fatal errors.
- Executed base, count, behavior, shuffled in that order, seed 351, 1ep, 300
  train/test steps, rollout 16, max_parallel=1. All four finished and emitted a
  Final test endpoint. No reruns, long training, or efficacy ranking occurred.
- Artifact audit found an output-directory metadata prefix error, not a model
  or simulation failure. Preserved all four originals in metadata_backup_20260905,
  corrected only paths using utils.logger, added regression coverage. Width lookup
  now derives from the existing actor, equivalent to the 128/128 smoke settings.
- Source logs retain exact smoke metrics, supervision errors, type reads and
  perturbations. Three modules have nonzero bounded biases; this alone establishes
  no control benefit. First pre-fit errors exceed persistence; all four smoke final
  tuples match. These outcomes were not used to retune seeds or hyperparameters.
- Set active state to H18 smoke passed / predictive and metric gates pending.
  Archived H17 scheduling metadata in-place as deferred, retaining its successful
  entry gate and untested efficacy status. H18 screening and confirmation remain
  unauthorized. Next: versioned 7F endpoint repair, common held-out predictive
  protocol, then frozen complete-batch analyzer before any new formal screen.

## 2026-09-06: Continue with endpoint repair, not another efficacy claim

- User asked to continue. Implemented a new versioned parser/aggregator rather
  than editing the old extraction code or overwriting source results. Checked
  episode completion, Final ordering, paired seeds, physical metrics and errors.
- First strict repair correctly stopped on repeated completions in 7G-D before
  creating partial outputs. Investigation found three interleaved worker/runner
  logs with two completed records each; all repeated Final metric strings match.
- Added an explicit opt-in identical-repeat numerical repair and regression test;
  conflicting repeated metrics remain rejected. Both Final line numbers and
  completion counts are retained. This is not certification of worker/checkpoint
  uniqueness and does not turn repeated runs into additional seeds.
- Executed repair v1: 18 7F and 45 7G-D rows; 18 and nine corrected tuples,
  respectively. Wrote paired ablations, placebo values, core ranks, mean/std,
  change ledger and 57-file source hash manifest under a NEW immutable directory.
  No original source changed. All seven new tests and 231 selected total tests pass.
- AI registered the next common held-out predictive protocol before collecting
  its data. Fixed trace/model seeds, identical transition pairing, training budget,
  phase perturbation checks and MSE thresholds. Marked collector/evaluator/data
  absent; no score, simulation, control training or formal authorization invented.
- Updated state with corrected real_observed interpretation, unresolved repeated
  execution provenance and downstream/external-baseline audit tasks. H18 formal
  50ep/200ep remains locked. No Word, final manuscript, or new training produced.
# 2026-09-06 H18 common-heldout execution entry

- User explicitly requested execution and verification of the pending experiment, then said continue.
- Implemented the already registered prediction gate without changing its thresholds, seeds, model or budget.
- New isolated collector, evaluator, JSON settings and 22 focused tests; full DBH regression suite: 253 passed.
- Current WSL inspection found no experiment controller or run.py before entry.
- The World JSON seed is not forwarded by the existing startup. New isolated SUMO runtime configs explicitly set the registered simulation seed and verify it via the engine; original simulator files remain untouched.
- Plan being executed: six 3600-step uniform-phase traces (train 401/402/403, heldout 411/412/413), then three predictor variants x three matched initializations, four epochs. No PPO training is authorized by this gate.
- Provenance and original input hashes will be frozen in the output registration before collection; no prediction scores yet at entry.
# 2026-09-06 H18 execution completed; safety escalation

- Executed the frozen v1 gate at 08:07-08:11 UTC: six trajectories COMPLETED, nine predictor fits COMPLETED, zero failed jobs. Every model used four epochs and 1080 updates. No control-screen or confirmation seed was used.
- Data structure/split/perturbation/support audit passed. Observed-transition phase composition perturbation: train 98.9881%, heldout 99.0172%; training action support 233-302 per intersection/phase.
- Independent checkpoint replay reproduced 27 prediction arrays, MSE and MAE, plus persistence and the simulator-seed error averaging. Numerical decision FAIL; count-control paired mean MSE gain +0.6009886751%, shuffled-control -0.8054121379%, persistence +65.6172292614%. No gate thresholds were changed after observing scores.
- Post-run telemetry revealed substantial collision-related vehicle counts and teleports. Added a read-only safety characterization, reproducing the old phase executor's yellow preparation bypass. No original world/agent/route/profile edit was made; this is not a repaired simulator or a new collection run.
- Physical validity is separately flagged; numerical failure is retained, not relabeled as success. Next priority is to preregister isolated signal-execution/simulation-safety diagnosis and require a matched re-baseline after any environment fix. No H18 long training, manuscript generation, seed deletion, or 10% control claim.
- Human/scientific decision still needed after safety diagnosis: whether a changed environment version warrants redoing formal baselines before resuming algorithm comparison. The user has authorized research execution; this note does not assert a new physical protocol is already frozen or run.
# 2026-09-06 S1 safety protocol registered

- Registered `experiments/s1-signal-execution-safety/protocol_v1.md` before implementing or running S1.
- Frozen factors: legacy/strict phase execution x 1.0/0.5 s simulation step, seeds 421/422/423, 3600 physical seconds, identical pre-generated uniform phase schedules and 10 s physical decision interval.
- Primary repair requirement is zero collision event steps and unique colliding IDs in every seed, plus zero direct green-to-different-green transitions. Teleports are reported separately and require a later control-representative <1% gate before formal baselines.
- OD, departures, route paths, demand=1.0, vTypes, actions and rewards remain fixed. No PPO training is authorized. Old and repaired environment metrics cannot be pooled.

# 2026-09-06 S1 implementation verified and execution entered

- Added an opt-in strict physical-time yellow transition state machine. Legacy execution remains the default; the S1 comparison explicitly tests legacy/strict at 1.0/0.5 s simulator steps.
- Corrected only the historical characterization test fixture to declare legacy mode. Added runner checks for frozen settings, deterministic schedules, green-state classification and isolated runtime SUMO configs.
- Focused safety tests pass 13/13 and the full DBH regression passes 266/266. The registered S1 pre-run audit passes with all input, protocol and implementation hashes frozen.
- Authorized work is limited to twelve sequential 3600-physical-second safety trajectories. `control_training_authorized=false`; no PPO run, reward/action/route change, or efficacy claim is permitted.

# 2026-09-07 S1-S4 safety continuation

- Continued from the registered S1 protocol. S1 ran 12/12 trajectories, then an
  independent verifier detected that strict preparation states contained no `y`.
  Preserved the original output and issued a separate inconclusive verdict.
- Registered S2 before changing yellow generation. Changed only the opt-in strict
  branch from generated all-red to generated yellow for closing signal links;
  legacy behavior remains default. Three 0.5-second randomized-action safety
  trajectories and independent verification pass the exact-yellow, collision,
  direct-transition and teleport gates. Full DBH regression after this repair
  passed 270 tests.
- Registered S3 before adding safety telemetry and matched Shared-PPO-LC smoke
  configuration. The first implementation attempt failed before training due to
  a missing model alias and is preserved under S3 v1. S3 v2 completed all three
  seeds, then the runner correctly stopped on raw hash drift caused solely by
  startup removing the final newline from simulator JSON configs.
- Independent S3 replay reproduced all results. Collision and exact-yellow gates
  pass, while teleport fractions are 23.1884%, 9.6486%, and 22.8553%. Logged
  q_loss is zero in all seeds; one episode supplied about 360 joint decisions and
  never crossed learning_start=5000. S3 fails and authorizes no long training.
- Registered S4 protocol with SHA-256
  `5D3D3F5D6F3CCC3C467A8850DF722085C504B92FC24B96B7F8BAC5A5E2EA6099`
  before its configuration/runner. Reused, without modification, the H16
  Shared-PPO-LC epoch-200 checkpoint sets for seeds 321/322/323. Source status and
  48 checkpoint hashes were frozen before execution; `train_model=false`.
- S4 completed 3/3 and passes both primary and independent verification. Each
  trajectory has 7200 telemetry rows/3600 physical seconds, exact 3-second yellow,
  zero collision events, zero direct green changes, all 9310 vehicles departed,
  and 2/0/2 teleports. No worker remains.
- S4 does not validate legacy effectiveness rankings and does not authorize a
  long run. It authorizes only preregistration of a matched short retraining
  screen in the repaired environment. Fixed OD, routes, action and reward were
  maintained throughout; no result was selected to satisfy the 10% aspiration.

# 2026-09-07 S5 matched repaired-environment protocol registered

- Registered `experiments/s5-repaired-environment-matched-screen/protocol_v1.md`
  before S5 implementation or training. The comparison is H4 Shared-PPO-LC versus
  H6 identity-initialized Shared-DBH-FiLM-PPO on new paired seeds 451/452/453.
- Frozen budget is 50 episodes, 7200 half-second train/test steps, action interval
  20, and max_parallel=2. Both methods retain fixed OD/routes/action/reward and
  the strict three-second yellow executor.
- Candidate advancement requires 2/3 paired queue wins, positive mean queue gain,
  bounded secondary-metric degradation, all-run integrity, and every-run safety.
  Ten percent remains an aspiration, not a selection or stopping rule.
- At registration, configuration, launcher, analyzer, status queue and training
  outputs do not yet exist. Implementation and static audits are the next action.

# 2026-09-08 H20 service-dynamics design after user redirection

- USER: summarize why the old algorithms underperform; redesign with lessons
  from leading transportation research. This redirects the incomplete H19 work
  toward a literature-grounded design, without presenting a prototype as a result.
- AI re-read the candidate evidence ledger, H18 FAIL decision, final-test repair
  interpretation, S4 independent verification and current phase-provider code.
- Identified distinct issues: small independent effects; screening-to-confirmation
  shrinkage; information/parameter confounds; aggregate rather than service labels;
  old environment physical validity and final-endpoint provenance defects.
- Wrote problem audit, six-source literature basis, equations and model/data
  contract for H20 BSD-PPO, and a machine-readable preimplementation plan.
- Removed the H19 default import added in this task; retained its source, tests,
  configuration and frozen protocol. Recorded unresolved H19 static problems.
- No H20 implementation or simulation is claimed. Proposed service labels need
  a new read-only collector; current aggregate logs are insufficient. Oracle type
  observations cannot stand in for deployable trajectory-based behavior estimates.
- Next bounded work is service-event measurement and predictive entry validation;
  screening and confirmation stay disabled until their stated prerequisites pass.

# 2026-09-08 H20 autonomous measurement and predictive execution

- USER requested autonomous completion without confirmation; later authorized
  concurrent jobs given40GB host memory. AI retained fixed routes/OD, actions and
  reward, and distinguished a10% acceptance threshold from a guaranteed result.
- Added isolated measurement/prediction runners, crossing and landmark modules,
  focused tests, frozen protocols, and independent review scripts. No legacy
  agent/world/trainer source or historical result was modified.
- Executed pilot321 and six v1 trajectories;9 predictor fits. v1 gate and
  independent label/input/decision audit PASS. Tested richer controls rather
  than promoting a weak-control prediction result directly into long training.
- Executed six richer-control trajectories in two workers;12 predictor fits.
  Oracle-vs-rich and history-vs-rich prediction gates passed. No heldout selection,
  dropped failed seed, replacement seed or new policy training was used.
- Predictive output directories: outputs/behavior_signal_summary/dbh_h20_predictive/
  v1 and rich_v2. Pilot: outputs/behavior_signal_summary/dbh_h20_measurement/v1.
- NEXT: startup and executed-action relevance data contract, then updating PPO
  smoke and preregistered paired short screen only when prerequisites pass.
  Delay/queue10% remains untested. Current sessions are not final algorithm proof.

# 2026-09-09 heartbeat: startup readiness

- Verified no active H20/run.py/SUMO process. Account quota snapshot: short window
  42% remaining, weekly75%; shared-account values, not per-task billing.
- Executed scripts/audit_h20_startup_readiness.py successfully over six rich_v2
  trajectories. Result NEW_PROSPECTIVE_COLLECTION_REQUIRED; no missing labels
  reconstructed or future measurements reused as pre-onset features.
- Added startup collection contract and advanced state to collector implementation
  and focused testing before new collection seed registration. Existing prediction
  gains remain valid within their sustained-green scope; control gain untested.
- Automation stays active at30 minutes; no healthy long job warrants a longer
  interval. No training, reset redemption, duplicate automation or Word generation.

# 2026-09-09 heartbeat: startup implementation

- No active experiment process. Shared-account quota30% short/73% weekly remaining.
- Implemented pure startup interval tracker and isolated read-only SUMO adapter.
  Explicitly records actual green action identity, pre-onset feature timestamp,
  initial queued/empty status, original-front crossing and competing censor reasons.
- Six focused tracker tests passed; adapter compiles but has NOT run in SUMO.
  History features are front-vehicle past observations with explicit sample count
  and span, not fully observed trajectories or calibrated driver classes.
- Next: freeze an isolated full-horizon measurement smoke with a unique output,
  source/checkpoint hashes and label audit, then execute. No new controller
  performance result and no policy training. Existing registered sources untouched.

# 2026-09-09 01:15 HKT heartbeat: quota pacing

- Confirmed no run_h20/run.py process. Account short-window remaining15%,
  weekly71%; scheduled reset2026-09-08T20:28:08Z (04:28 HKT).
- Conservatively deferred a new high-consumption implementation/simulation
  preparation round near the15% guardrail. No existing experiment was interrupted.
- Updated existing dbh-drl heartbeat to200 minutes, preserving prompt, task,
  constraints and ACTIVE status. This targets a recheck after the reset.
  Next heartbeat should recheck quota, restore30 minutes when appropriate and
  execute startup-smoke registration/implementation. No reset credit redeemed.

# 2026-09-09 04:36 HKT heartbeat: startup smoke executed

- Verified quota reset:100% short/70% weekly remaining at entry; restored existing
  heartbeat to30 minutes, preserving ACTIVE status and complete task prompt.
- Registered protocol_startup_smoke_v1.md, implemented isolated launcher,
  executed full-horizon frozen-policy smoke and reran19 unit tests (all PASS).
- Smoke PASS,9302 startup records,8229 linked crossing events; unchanged final
  endpoint and frozen input/checkpoint verification PASS. No policy training.
- Next action advanced to independent startup prediction registration and
  execution, not rerunning this completed smoke. Source, output and decision:
  scripts/run_h20_startup_smoke.py;
  outputs/behavior_signal_summary/dbh_h20_startup/smoke_v1/decision.json.

# 2026-09-09 05:07 HKT heartbeat: independent startup model preparation

- Verified no running H20/run.py process; shared quota47% short/61% weekly.
- Added protocol_startup_prediction_v1.md, stable interval likelihood,5 numeric
  unit tests (PASS), and a derived collector adding causal deceleration fraction.
- No simulation or model fitting claimed this round. Next concrete action:
  implement collection/fitting launcher, verify unused seeds and input hashes,
  register execution snapshot, run six trajectories with two workers. Current
  protocol sets new train651..653/test661..663/model761..763; pilot excluded.

# 2026-09-09 09:37 HKT heartbeat: completed batch independently audited

- Read state, findings and log. Live WSL process query found no experiment process;
  predictive_v1 status COMPLETED 6/6, decision records twelve fits. Did not rerun.
- Shared quota remaining87% short/52% weekly; not task-specific billing. Kept
  existing30-minute heartbeat; no reset credit redeemed.
- Executed scripts/audit_h20_startup_prediction.py: arithmetic/hashes PASS.
- Added and executed scripts/audit_h20_startup_resolution.py: all44,566 selected
  event intervals include zero; no positive-exposure censors. Original failed
  gate preserved, interpretation upgraded to explicit measurement inconclusiveness.
- Registered protocol_exact_onset_probe_v1.md. Next implement and unit-test a
  read-only exact-onset hook before a unique single instrumentation replay.
  No policy training, route changes, endpoint changes or claimed10% improvement.

# 2026-09-09 10:07 HKT heartbeat: exact-onset isolated implementation

- Read research records and queried live WSL processes. Initial pgrep expression
  suffered shell pipe interpretation; replaced with ps -C python, no Python
  experiment process present. No batch restarted.
- Shared quota57% short/48% weekly remaining at entry, reset timestamps read
  from quota tool. Existing30-minute automation retained.
- Added utils/behavior/exact_startup.py and tests/test_h20_exact_startup.py.
  Ran python -m unittest tests.test_h20_exact_startup tests.test_h20_startup:
  11/11 PASS. Existing frozen collector and controller sources unchanged.
- Next: register a unique exact-onset probe launcher and hashes, execute the
  single frozen-policy replay authorized by protocol_exact_onset_probe_v1.md.
  No new simulation or policy-training result claimed this round.

# 2026-09-09 10:37 HKT heartbeat: exact-onset replay executed

- State/findings/log read; ps -C python found no current experiment process.
  Shared quota35% short/44% weekly at entry, existing30-minute cadence retained.
- Added scripts/run_h20_exact_onset_probe.py; registered source hashes and copied
  checkpoint manifest before child launch. Unique output directory acts as an
  exclusive claim; existing outputs cause refusal, not overwrite.
- Executed python scripts/run_h20_exact_onset_probe.py in WSL tc_cu128.
  Exit0, full-horizon probe PASS,184.947 seconds,9302 records,7374 queued events,
  7315 positive-lower-bound events; unchanged final endpoint and safety PASS.
- Next independent review and a fresh predictive protocol, not policy training.
  No route/action/reward change, no10% control-gain claim, no user action needed.

# 2026-09-09 11:07 HKT heartbeat: independent onset audit completed

- Read research-state/findings/log; live ps query shows no Python experiment.
  Account remaining19% short/41% weekly at entry; reset1788935972 seconds.
  Existing30-minute cadence retained, no credit redeemed.
- Added/executed scripts/audit_h20_exact_onset.py, exit0 PASS. Verified all
  registered hashes, event linkage/counts, original final endpoint and safety
  decision. Audit scope is explicit, not an independent simulator safety rerun.
- Exact labels:7315 in[0.5,1] and59 in[0,0.5]. Deferred further startup fits due
  to limited label variation; selected multi-vehicle discharge measurement as
  next bounded hypothesis requiring preregistration. No new simulation/training.

# 2026-09-09 11:37 HKT heartbeat: adaptive quota deferral

- Read state/findings/log; live WSL ps -C python shows no experiment process.
- Account shared short-window remaining13%, weekly41%; reset2026-09-09T06:39:32Z.
  Below the15% guardrail, deferred new implementation and experimental rounds.
- Updated existing dbh-drl heartbeat to190 minutes, preserving prompt, ACTIVE
  status and associated task. Next check is intended after the reset; verify
  actual quota then restore30-minute cadence and advance multi-vehicle discharge
  registration. No reset credit redeemed, no running task interrupted.

# 2026-09-09 14:48 HKT heartbeat: discharge measurement registered

- Read research records; ps query found no Python experiment. Quota reset
  verified100% short/39% weekly remaining; restored existing heartbeat30min,
  preserving complete prompt, ACTIVE state and associated task.
- Registered protocol_discharge_measurement_v1.md before implementation.
  Added identity-preserving DischargeCohort with explicit censoring and fixed
  horizon eligibility; tested original identities, phase and physical precedence,
  lane changes, empty cohorts, end censoring and unobserved time rejection.
- WSL command: python -m unittest tests.test_h20_discharge_cohort
  tests.test_h20_exact_startup tests.test_h20_startup. All20 tests PASS.
- Next implement SUMO adapter and one registered frozen-policy replay. No
  new simulation, model fit or policy update this round; no efficacy claim.

# 2026-09-09 15:20 HKT heartbeat: discharge adapter and replay executed

- Read records and live ps: no Python experiment at entry. Shared quota59% short,
  33% weekly; retained30min cadence. Added discharge_collector.py and isolated
  run_h20_discharge_probe.py, source registration precedes launch, no overwrite.
- Adapter compiles. Executed WSL python scripts/run_h20_discharge_probe.py:
  exit0,193.201seconds, measurement gate PASS,3804 eligible multivehicle cohorts.
  Original endpoint identical, safety and hashes PASS; no policy training.
- Next audit count variation conditional on cohort size and selection effects
  before fitting any predictor. All censored/empty records retained.

# 2026-09-09 15:50 HKT heartbeat: conditional variation audit

- Read state/findings/log; no Python process. Shared quota43% short/30% weekly;
  retained30min cadence. Added/executed audit_h20_discharge_selection.py, exit0.
- Verified registered discharge hashes. Found106 deficits among3804 eligible
  cohorts and substantial phase-dependent eligibility, especially size>=4.
- Created discharge_duration_followup_contract.md. Next audit earliest censor
  timestamps and unit-test duration label construction before new fits. No new
  simulation or training, no seed selection or modification of completed outputs.

# 2026-09-09 16:20 HKT heartbeat: duration labels tested

- Read research records, no Python process; quota32% short/29% weekly remaining.
- Added discharge_duration.py, five passing unit tests and
  audit_h20_duration_availability.py; WSL audit exit0, hashes match.
-4530 labels available:3698 completed/832 censored. Pure phase censor timing
  is recoverable from the frozen implementation; mixed unknown timing rejected.
- Next independent predictive preregistration and execution; no pilot fitting,
  simulator rerun or policy update this round.30min cadence unchanged.

# 2026-09-09 16:50 HKT heartbeat: independent duration protocol frozen

- State/findings/log read; no Python experiment. Quota22% short/27% weekly;
  existing30min cadence retained. Searched H20 protocol/state for proposed seeds,
  no prior matches; full runtime/output uniqueness still required before launch.
- Added protocol_discharge_prediction_v1.md, specifying6trajectories/12fits,
  feature definitions, censored-data gate, shuffle constraints and decision rule.
- Next implement and test launcher, then execute once hashes are registered.
  No new experiment or result claimed during protocol preparation.

# 2026-09-09 17:20 HKT heartbeat: feature implementation

- Read state/findings/log; no Python process. Shared quota15% short/26% weekly.
- Completed bounded feature helper and four unit tests, all PASS via WSL
  python -m unittest tests.test_h20_discharge_features. No batch launched near
  quota guardrail. Next implement remaining frozen launcher after quota check.
- Added discharge_features.py/tests; unchanged protocol and prior results.

# 2026-09-09 17:50 HKT heartbeat: quota pacing

- Read state/findings/log and checked live WSL Python processes: none.
- Account short remaining8%, weekly25%, reset2026-09-09T11:48:40Z. Deferred
  new research implementation below15% guardrail. No active run interrupted.
- Updated existing heartbeat to125min, preserving full prompt/task/ACTIVE status.
  After reset verify quota, restore30min and continue discharge prediction launcher.
  No credit redemption or new experiment. Frozen protocol unchanged.

# 2026-09-09 19:56 HKT heartbeat: discharge prediction executed

- Quota reset100% short/24% weekly at entry; restored30min cadence. No preceding
  Python process. Added run_h20_discharge_prediction.py and registered extra hashes.
- WSL python scripts/run_h20_discharge_prediction.py completed6trajectories,
  12fits with2workers, exit0; no remaining Python process. Oracle/history gates
  PASS, predictive NLL gains29.00%/5.49%, not queue/delay gains.
- Next independent label/score/protocol audit before action-relevance validation.

# 2026-09-09 20:27 HKT heartbeat: independent audit executed

- Read state/findings/log, no Python process. Shared quota48% short/16% weekly.
- Added/executed audit_h20_discharge_prediction.py in WSL, exit0 PASS; verified
  all36 score keys/arithmetic, registered hashes, six safety decisions and raw
  cohort/crossing identity linkage. No fitting or new simulation.
- Next saved-checkpoint inference replay, then action-relevance preregistration.
  Audit explicitly does not yet reproduce predictions or identify causal actions.

# 2026-09-09 20:57 HKT heartbeat: saved model inference replay

- Read records and live process state; no preceding Python run. Quota38% short,
  15% weekly remaining (shared account). Kept30min cadence.
- Added/executed replay_h20_discharge_scores.py:36/36score reproductions PASS,
  maximum error0.0, no optimization. All saved models/scalers loaded, stratified
  shuffle reconstructed. Existing outputs untouched; added dedicated audit JSON.
- Next bounded action-relevance protocol. No queue/delay improvement claimed.

# 2026-09-09 21:27 HKT heartbeat: action replay gate registered

- Read records; live ps no Python process. Quota28% short/13% weekly shared.
- Inspected world strict-phase Python state and searched relevant modules for
  save/load-state support; chose fresh-process action-tape pairing feasibility
  instead of unverified simulator-only state restore.
- Registered protocol_action_replay_feasibility_v1.md: two identical600s
  engineering replays, per-step state matching, no interventions until PASS.
  Implementation/tests next; no simulation or training launched this round.

# 2026-09-09 21:57 HKT heartbeat: replay comparator tested

- Read research files; no live Python process. Quota20% short/12% weekly shared.
- Added replay_state.py and seven comparator tests; WSL unittest exit0 PASS.
  No new simulation, policy update or action-value result.
- Next integrate action tape capture/replay with the registered600s harness.

# 2026-09-12 replay result recovery and continuation

- Read state/findings/log and live WSL ps: no Python process. Found unrecorded
  Sep9 completed capture/replay result; did not repeat either simulation.
- Independent PowerShell JSON row/time/event audit and SHA256 file comparison
  PASS:1200rows each, exact tape equality,6registered hashes and32checkpoints
  unchanged; collision/teleport counts0. Saved post_run_audit.md with scope limits.
- Account shared quota remaining88% short,98% weekly. Restored existing dbh-drl
  heartbeat from300min to30min via automation tool, preserving full prompt/thread.
  No reset credit used. File timestamps not treated as precise runtime estimates.
- Registered protocol_single_phase_probe_v1.md before code/run: seed811,
  capture/control/intervention600s, fixed target/time, no policy training.
- Updated previously stale research state. Next implement/test that bounded
  protocol with complete resolved input hashes, then execute its three runs.

# 2026-09-12 explicit user continuation: single-phase probe executed

- Added scripts/run_h20_single_phase_probe.py; py_compile PASS. Existing
  protocol retained sequential three-run budget; no policy/route/reward changes.
- Executed WSL tc_cu128 Python script; controller440 and capture441 observed.
  All3runs completed in26.14/24.38/24.46seconds. Final live ps no Python.
- Replay/prefix/action-boundary checks PASS, no physical events. Recorded global
  queue cost increases67.5 vehicle-seconds under prescribed local intervention.
- Hash gate false: only generated cfg seed rewritten811->42 by legacy logger.
  Runtime XML811/net/route unchanged; result remains NOT PASSED. No automaticretry.
- Saved execution_audit.md. H20 simulations33, policy training0, final targets
  unmet. Next resolve effective configuration metadata and actual-yellow audit.

# 2026-09-13 recovery close-out

- Added opt-in frozen_sim_config guard and five unittest cases. Legacy default
  path remains unchanged. v2 initialization failure preserved; v3 completed3runs.
- Read recovery_v3 decision and executed_yellow_audit: PASS,2117segments all3s.
  No new queue/delay improvement. H20 completed simulations36, policy updates0.
- Live WSL ps no Python process. Shared quota remaining83% short/82% weekly.
- Registered protocol_multi_intersection_actions_v1.md: seeds821-823,fourfixed
  locations,18runs,paired network costs. Not launched. Next implement the bounded
  multi-location runner, test and execute; do not repeat completed recovery.

# 2026-09-13 multi-location batch execution

- Read records and quota:60%short/78%weekly remaining. WSL18919MBavailable,
  swap0, no existing Python. Added run_h20_multi_actions.py and2passing tests.
- Ran tc_cu128 Python scripts/run_h20_multi_actions.py, seeds821-823,18runs,
 2workers, controller flock and exclusive outputs. No policy updates.
- All18subprocesses completed; seed decisions821false,822true,823true.
  All replay/prefix/request/yellow/hash checks pass; safety failure821rank5.
- Ran summarize_h20_multi_actions.py:12pairs,11valid, one teleport vehicle13.30
  at578s, no collision recorded. Preserved full diagnostics including unsafe pair.
- H20 simulations54. Next saved-trajectory causal/safety audit, not policy
  screening, not repeated training to seek a favorable result.

# 2026-09-13 offline teleport investigation

- Read state/findings/log; no Python processes. Shared quota81%short/66%weekly.
- Added and executed audit_h20_teleport_trace.py, reading existing control/rank5
  tapes only. Saved lane changes and sampled vehicle states without rerunning.
- Vehicle13.30 intervention maximumstop300s versus control25.5s; intervention
  remains -E28_2 until578s, control exits at304s. No reason code in saved log.
- Next map saved J20 signals to the lane movement and inspect downstream traffic
  to distinguish missed service from blocking. Safety gate remains failed.

# 2026-09-13 movement-service audit completed

- Read records; no Python process. Shared quota52%short/61%weekly remaining.
- Ran audit_h20_movement_service.py on existing net XML and two saved tapes.
  J20 link5 left turn red277.5s in intervention; control green7s/yellow3s.
  Downstream empty in multiple recorded samples. No simulation or policy update.
- Saved movement_service_audit.json. Identified open-loop frozen-tape limitation:
  future requests do not react to the newly stranded queue. No retrospective
  waiver of the failed safety gate. Next preregister closed-loop continuation
  with the same frozen policy, explicit random-number coupling and safety tests.

# 2026-09-13 closed-loop diagnostic registration

- Read all research records; no live Python. Shared quota22%short/56%weekly.
- Inspected PPOAgent test action and trainer call: deterministic argmax,test=True.
- Registered protocol_closed_loop_probe_v1.md before implementation/launch:
  six600s paired runs, reused diagnostic seeds821-823, rank5, feedback after310s,
  fixed safety and outcome windows. Explicit state-dependent SUMO RNG limitation.
- No new simulation or efficacy claim. Next implement and test this bounded
  feedback adapter, then run; do not repeat the open-loop batch.

# 2026-09-13 six-run closed-loop execution

- Read state/log/findings and live ps; no duplicate process. Quota79%short/51%weekly.
- Added optional feedback adapter to multi runner (default unchanged), closed-loop
  wrapper, deterministic-test assertions and requested-action logging. Existing
  two boundary/yellow tests PASS. New runtime checks verify no later overrides.
- Executed run_h20_closed_loop.py,2workers,6runs. All seeds821-823PASS; retained
  distinct configs/outputs. H20 completed simulations60, new policy trainings0.
- Paired short/long observation windows give mixed signs; no10percent claim.
  Next freeze action-conditioned behavioral representation, target horizon and
  independent validation split; do not fit/reselect on these diagnostic seeds.

# Action-value feature implementation

- Re-read records/live ps; no processes. Quota97%short/37%weekly remaining.
- Registered action-value pilot contract, independent train/test simulator seeds,
  fixed300s feedback target and safety gates before collection. Added33dim schema
  and four passing tests for matched dimensions, temporal leakage and validity.
- Availability remains common-only to avoid duplicate-regressor regularization
  confounds. No oracle behavior inputs. No new simulation/training this round.
- Next implement seed830 two-branch collector smoke, then registered collection
  only if identity, timestamp and safety checks pass. No final efficacy claim.

# 2026-09-13 Seed830 collector integration and model-design correction

- Executed scripts/run_h20_feature_smoke.py in tc_cu128; two branches completed
  with passed gate. Independently ran scripts/audit_h20_feature_smoke.py: PASS.
  No Python processes remain after batch. No duplicate batch launched.
- Queue integral300-600 control18707.5/intervention18708.0 vehicle-seconds;
  this engineering result is not behavior-policy efficacy. Models not updated.
- Found additive linear state/candidate concatenation structurally unable to
  change state-dependent rankings. Registered v2 amendment BEFORE pilot collection
  or fitting; introduced action-block design without altering environment/policy.
- python -m unittest tests.test_action_value_features tests.test_action_value_interactions:
  7PASS. Future rejected; constructed history-dependent preference reversal works.
- Shared account quota remaining62%short/31%weekly, not this task's cost. No reset
  redeemed. Simulation timestamps show approximately3min for preparation+2runs.
- Next: four-location/exhaustive-action collector implementation and validation,
  then frozen78-run pilot, not formal performance claim. No pending local process.

# 2026-09-14 Autonomous four-location collector smoke

- Read state/findings/log and WSL ps: no Python process before launch. Account
  shared remaining38%short/28%weekly (reset epochs1789324248/1789822624), not
  task-specific spending. WSL available18808MB, swap0. No reset redeemed.
- Registered engineering seed834,13runs,600s, four ranks and exhaustive legal
  phase alternatives before implementation/launch. No fitting on this seed.
- Added action_collection_plan, run_h20_action_collection and3plan tests;
  extended runner offset support with default1 behavior retained.
- Ran unittest plan/features/interactions:10PASS; old multi_actions and
  frozen_sim_config regression:7PASS. No environment/reward/action changes.
- Detached invocation in tc_cu128: python -u scripts/run_h20_action_collection.py,
  controller PID406. Unique launcher log collection_smoke_v1_launcher.log;
  output collection_smoke_v1. Observed live preparation at86s; no child yet,
  therefore no claimed completed new runs. Existing62 total remains unchanged.
- Existing dbh-drl heartbeat updated120->30minutes, prompt/thread preserved.
  Monitor running batch only; after completion inspect every branch gate before
  launching H20_ACTION_PILOT=1 registered78-run collection. Never duplicate.
- Startup follow-up: capture finished; real controller406 and rank0_1 child451
  observed at206s. Logs confirm16linked intersections, unchanged baseline policy,
  only-signal-control, behavior reward disabled. Batch still running.

# 2026-09-14 00:44 heartbeat completion check

- Read current records, completed decision and WSL ps:13/13 engineering branches
  completed; existing gates alltrue; no Python controller/child remains.
- Shared quota12%short/24%weekly, reset epochs1789324249/1789822625. Per explicit
  under15% rule defer new high-cost round; no78-run pilot or training launched.
- Flag equal aggregate outcomes across distinct alternatives for raw executed
  phase review next. Do not infer executed-action diversity from requests alone.
- Updated completed simulation count62->75; no policy efficacy claim. Preserve
  every log/seed and original passed gate report; pending additional review is
  separate from those already passed engineering checks.
-13 child runtimes sum266.92s, range18.96-24.78s excluding setup/audits.
  Short quota resets2026-09-14 02:30:49+08:00. Existing heartbeat30->120minutes
  to follow after reset, same prompt/thread preserved; no reset credit consumed.

# 2026-09-14 02:46 executed-phase audit and registered pilot

- Read state/findings/log, WSL ps empty. Account shared short100%remaining after
  natural reset; weekly23%, reset epochs1789343191/1789822624; no credit redeemed.
- Ran scripts/audit_h20_executed_actions.py to completion: intended green12/12,
  pairwise lamp differences12/12; vehicle trajectory equality6/12. Saved
  collection_smoke_v1/executed_action_audit.json. No missing branch discarded.
- Added prospective executed-green and startup audit gates;17unit/regression
  tests PASS. Existing smoke outputs retained, no retroactive edits.
- Started H20_ACTION_PILOT=1 python -u scripts/run_h20_action_collection.py,
  detached controller417, unique pilot_v2_launcher.log/output.78runs planned,
  train831-833, holdout841-843; frozen ridge protocolv1+amendmentv2 unchanged.
- Only preparation observed initially; completed total remains75, no new fits
  or policy updates claimed. WSL available17442MB during audit, swap0.
- Heartbeat120->30minutes, same task/thread/prompt. Estimated batch tens of
  minutes including model-copy preparation and audit IO; monitor, do not duplicate.

# 2026-09-14 03:20 healthy pilot monitoring

- Live controller417 at31m43s;40completion files of78. Seeds831/832 fully
  audited13each and PASS;833/841 between branches with newly written partial
  audits at03:20:57/59. No child at snapshot reflects completed-child auditing,
  not proven stale RUNNING; did not restart or duplicate anything.
- Latest child log tails show normal fixed-policy/only-signal configuration.
  WSL available15276MB, swap0. Account shared remaining65%short/17%weekly,
  reset epochs1789343192/1789822624; not task cost, no reset redemption.
- Batch remains running; no intermediate model fitting or protocol edits.
  Keep30min follow-up; process/audit IO is included in ETA, not just SUMO time.

# 2026-09-14 03:52 pilot completion and frozen fit

- Read state/findings/log/status/liveps:78completed, gatesPASS, no Pythonprocess.
  Account remaining58%short/16%weekly, shared not taskcost. No reset used.
- Added fit_h20_action_value.py and two ridge tests (2PASS), executed fit once.
  Input96action rows,12train/12heldout states; alpha1,120dim disjoint action
  blocks, train-only stdwithoutcentering, nointercept, deterministictielowestID.
- Output ridge_v2/decision.json, predictions.csv, action_choices.json and input
  hashes. MAE improves5.08199% but regret only1/3seeds, fails registered2/3gate.
  DO_NOT_PROMOTE; no policytraining. Total simulations153, actionvaluefits2.
- Training-only baseline prediction error observed .124224/.102545 despite
  exactlyzero baseline delta targets. Registered one anchored contrastCV
  hypothesis,6fitsmaximum using831-833only. Implementation/execution next;
  do not reuse841-843 for selection or claim the new hypothesis already passed.

# 2026-09-14 04:26 anchored training-only CV

- Records read; liveps empty. Shared remaining46%short/14%weekly; reset epochs
  unchanged1789343192/1789822624. No reset redemption or experiment launch.
- Implemented fit_h20_anchored_cv.py and identity/antisymmetry test. Combined
  with ridge tests3PASS. Executed script once,6fits,831-833only, noholdout read.
- Result STOP_ANCHORED_CANDIDATE: historyMAE1.720439469 vs1.675369645;1/3regret
  folds improve and831degradation gate fails. Results/models/provenance retained.
- Total actionvaluefits8, simulations153,policyupdates0. No allowed promotion
  to policytraining. Wrote interpretation; next bounded evidence review of
  phase-specific history and identifiability, not another linear-model sweep.

# 2026-09-14 04:58 training-only design audit

- Read records and liveps(empty); shared remaining37%short/13%weekly, reset
  epochs1789343192/1789822625. No credit redeemed; not task spending.
- Executed audit_h20_identifiability.py,2.19s. Read831-833features only;
 48x120rank48bothdesigns; history nonconstant but no phase-resolved fields.
- Saved training_identifiability_audit.json and training_design_review.md.
  No extra fit/seed/trajectory; total153simulations and8actionvaluefits unchanged.
- Next offline current-phase membership feasibility audit using training
  pre-action snapshots only; prohibit relabeling current lane as historical lane.

# 2026-09-14 05:30 phase membership feasibility

- Read records/liveps(empty). Shared quota25%short/11%weekly, reset
  epochs1789343192/1789822624; no credit redemption.
- Implemented/executed audit_h20_phase_membership.py (7.71s), training831-833
  only, snapshots<=300s.12/12joins;45phase countMATCH,0mismatch,3unobserved.
- Preserved phase_membership_audit.json with passedfalse (incomplete mapping).
  No model fitted or simulation started. Next resolve only missing static phase
  maps against training-only crossseed evidence; do not fabricate phase IDs or
  interpret current lane as past lane. Existing failed candidates stay stopped.

# 2026-09-14 06:03 static mapping audit

- Records/liveps checked(empty). Shared remaining16%short/10%weekly; no reset.
- Cross-training maps agree but still3missing(v2). Static XML has singleprogram
  with4uniquegreens and3observedmatches, allowing unique remaining state/ID.
- Executed revised audit twice(~7.8s each);v3PASS48/48counts and12/12joins.
  No guessed order, no future/holdout states. Preserved earlier incomplete files.
- No newfit/simulation. Next preregister reduced phase-relative hypothesis and
  training-only gate before any fitting. Existing failed candidates remainstopped.

# 2026-09-14 08:07 continuity after quota reset

- Re-readrecords/liveps(empty). Sharedshort100%/weekly4%remaining; resetepochs
  1789362456/1789822625. Prior trigger showed exhausted shortwindow; do not infer
  unrecorded intervening work. No credit redeemed.
- Registered protocol_phase_relative_v1 before fits, implemented7dim schema.
  unittest tests.test_phase_relative_features:2PASS,1.73s. No fits or simulations.
- Next implement6registered CV fits831-833only, no841-843read. Given near-exhausted
  weekly quota conserve research scope; extend existing check30->120minutes,
  preserve task/thread and full constraints. No new compute batch started.

# 2026-09-14 user continuation: final bounded phase candidate

- Re-readrecords/liveps(empty). Account shared remaining98%short/100%weekly;
  changed quota observed, cause not inferred; no reset tool called by this agent.
- Added phase-relative mode to existing CV runner(default preserved), wrapper;
 5unit testsPASS. Executed fit_h20_phase_relative.py once,6fits,7.03s.
- MAE6.26058%lower but regret1/3folds =>STOP_PHASE_RELATIVE_CANDIDATE.
- Initial inline audit command failed PowerShell quoting before any analysis;
  replaced with audit_h20_phase_cv_result.py,6/6arithmetic checksPASS. No refitting.
- Actionvaluefits14,simulations153,policyupdates0. Created branch_closure_report;
  bounded3candidate budget exhausted. Pause automation with full prompt preserved,
  no global optimality/impossibility claim and no successful final algorithm.

# 2026-09-14 H21 algorithm redesign

- User requested genuine redesign after rejecting continued H20 repairs.
- Added design and engineering protocol under experiments/h21-network-service-control.
- Added utils/behavior/network_service_control.py and tests/test_h21_network_service_control.py.
- Executed WSL Python: -m unittest discover -s tests -p test_h21_network_service_control.py -v.
- Result: 5/5 PASS, 1.798 seconds test time, seeds901/902, synthetic arrays only.
  One harmless tensor-to-scalar test warning; no simulation or control gain claimed.
- Real process check found no Python experiment before work. No training launched.
- Shared quota observed: short remaining71%, weekly95%; not task-specific cost.
- Next: preregister movement-label and exact reward replay audit, then integrate
  causal prediction, phase-safe rollout, and matched traffic-only ablation. Existing
  reward, action execution and route inputs remain unchanged.

# 2026-09-14 H21 reward and label contract execution

- Read current research files and real WSL processes: no Python experiment running.
- Froze protocol_adapter_v1.md before implementing service_contracts.py and tests.
- Executed unittest discover -s tests -p 'test_h21*.py' -v in WSL tc_cu128.
  9 tests PASS, 2.292s; 128 actual-reward-method fixtures seed903. No SUMO run.
- Road-weighted queue aggregation confirmed; no existing reward/action/route edits.
- Account shared remaining47%short/92%weekly; reset1789365231/1789952031.
  This is account usage, not a measurement of this task's cost.
- Existing dbh-drl automation resumed ACTIVE, 30min, same associated thread and
  full original constraints retained with H21 progression appended. No duplicate.
- Next live trace audit must be preregistered; control benefit remains unverified.

# 2026-09-14 H21 live trace execution

- Read state/findings/log and real empty WSL process query. Shared quota31%short,
  89%weekly; account consumption not task cost. WSL available18929MB,swap0.
- Froze protocol_live_trace_v1.md; added run_h21_live_trace.py isolated read-only
  observer around capture harness. Preserved core algorithm/reward/routes.
- Executed python scripts/run_h21_live_trace.py in WSL tc_cu128,SUMO_HOME=/usr/share/sumo.
- Seeds904/905,two workers,600s each,1200steps. Child wall23.021/23.075s, plus
  registration/checkpoint/hash preparation. Both passed; logs retained.
- Confirmed crossings3690/3697;reward checks19184each,max error0;unknown/lane changes
  5763/5620. No collision/teleport,yellow passed,input hashes unchanged.
- Final controller exit0 and live Python process query empty. No new training.
- Next eligibility/unknown transition audit; no saturation labels authorized yet.

# 2026-09-14 H21 offline transition audit

- Read records and live WSL processes(empty), quota100%short/85%weekly remaining;
  account counters only, no reset redemption. Short reset1789388036.
- Froze protocol_transition_audit_v1.md, added audit_h21_transitions.py and two tests.
- Tests PASS; executed audit with --source outputs/behavior_signal_summary/dbh_h21/live_trace_v1
  --network data/raw_data/changsha4x4/changsha4x4.net.xml
  --output outputs/behavior_signal_summary/dbh_h21/transition_audit_v1.
- Exit0, audit gate false: initial_scope fails both seeds, all other checks pass.
 21.122s;7387crossings exact,11383same-edge changes,0unresolved. Source hashes saved.
- Failure preserved, no whole-batch rerun. Next freeze restricted dataset with
  warmup and realized discharge target; no latent saturation label authorization.

# 2026-09-14 H21 scoped dataset and actual paired fitting

- State/records read; real Python processes empty before execution. Quota remaining
  84%short/82%weekly(account-wide). Froze protocol_realized_prediction_v1.md.
- Added run_h21_realized_prediction.py, boundary test and independent prediction
  audit. Boundary test PASS. Ran script under timeout600 with --source
  outputs/behavior_signal_summary/dbh_h21/live_trace_v1 --network
  data/raw_data/changsha4x4/changsha4x4.net.xml --output
  outputs/behavior_signal_summary/dbh_h21/realized_prediction_v1.
- Two actual model fits,5epochs each, CPU2threads;26.642s.100224rows/seed,
  192movements,train904/evaluation905,initialization906. No SUMO or policy update.
- History fails MAE/NLL/positive-error gates. Status COMPLETED,passed=false; retain
  both weights/predictions/losses and negative decision. Do not promote or retune905.
- Independent arithmetic audit11/11PASS,0refits. Next preregister one explicit
  current-state bypass/history-residual candidate with fresh trajectories.

# 2026-09-14 B22 baseline-first scope and smoke

- Froze experiments/b22-baseline-selection/protocol_v1.md, seed1101, two workers.
- Executed scripts/run_b22_baseline_smoke.py: eight configurations, seven process
  completions and one SOTL checkpoint-interface failure. Five learned candidates
  updated weights but failed registered safety gate due to teleport events.
- Executed scripts/run_b22_sotl_recovery.py: isolated adapter recovery PASS.
- Found inconsistent native lane-delay aggregation. Added read-only independent
  calculator and ran scripts/test_b22_common_evaluation.py in tc_cu128:5/5PASS.
- No formal screen launched. Final WSL ps query has no training or SUMO process.
- Shared quota observed earlier this turn:95%short/70%weekly remaining, not task
  spending. Existing automation update rejected as missing; not recreated.
- Next: live common-evaluator verification and separately frozen readiness stage,
  then matched-budget selection. H21 suspended. All negative smoke logs retained.

# 2026-09-15 B22 common evaluation passed and screen launched

- Added reusable read-only metric accumulator; import-path test first failed, was
  fixed without changing formulas, then6/6 unit tests PASS.
- Frozen protocol_common_evaluation_v1.md and executed eight configurations with
  two workers. All8/8 pass common evaluation; ranking remained prohibited.
- Queue native/common absolute difference0 for every method. Learned delay maximum
  difference1.65e-8. FixedTime/MaxPressure/SOTL native delay is about12x common,
  validating the comparability blocker rather than any performance conclusion.
- Parsed final-test step logs: smoke teleports mostly occur during final test; zero
  collisions. Retained original failed safety gate and all logs.
- Audited FRAP/MPLight/SAC/CoLight and deferred them pending phase/config interfaces.
- Frozen protocol_screen_v1.md and generated24 unique configs,3 seeds,50ep learned
  budgets,3600s final tests. Structured pre-run check PASS.
- Two detached launcher attempts failed before claim because Windows arguments lost
  repo path; logs preserved as controller_launch_attempt1/2. No run state changed.
- Added deterministic PowerShell-to-WSL launcher; foreground precheck PASS. Launched
  one controller with two workers. Initial active runs: FixedTime seeds1111/1112.
- Created heartbeat automation b22-strongest-baseline-screen at two-hour cadence.
  Shared quota read as85% short and55% weekly remaining; account-wide, not task cost.
- User requested more parallel execution. Recorded protocol_screen_v1_parallelism_
  amendment.md before launch. With two DQN children at ~one CPU core each,18GB
  available memory,swap0,GPU1.56/16.30GB, launched one sidecar for the final queued
  Shared-PPO-LC seed1113 task. Verified three children and no sidecar error; after
  launch memory16.9GB,swap0,GPU1.75/16.30GB. Automation updated; no fourth worker.
- User requested three more runs. Recorded parallelism_amendment_2 before launch;
  added three audited sidecars sequentially for Shared-PPO-LC1112/1111 and PPO-LC1113.
  Verified COMPLETED9/RUNNING6/PENDING9/FAILED0 and six distinct child PIDs. After
  launch WSL available12.7GB,swap0,GPU2.76/16.30GB. Automation hard limit updated6.
- User requested another three concurrent runs. Read current state and verified six
  live children before editing: WSL available12578MB,swap0,GPU2851/16303MB.
  Recorded protocol_screen_v1_parallelism_amendment_3.md, added a hash-audited
  sidecar v3 plus a deterministic PowerShell launcher, and compiled the Python
  runner successfully. Sequentially claimed only the frozen tail targets
  PPO-LC1112, PPO-LC1111 and PPO1113. Each target changed PENDING to RUNNING and
  each sidecar registration recorded active-child counts6,7,8 before claim.
  Final audit: COMPLETED9/RUNNING9/PENDING6/FAILED0, nine unique child PIDs, no
  harmful sidecar error, WSL available7189MB,swap0,GPU3840/16303MB. Parallelism
  ceiling is9; no tenth worker. No method/configuration/evaluator change and no
  early baseline conclusion.

# 2026-09-14 H21 residual candidate executed and rejected

- Read state/findings/log and empty real Python process query; shared quota66%
  short/79%weekly remaining. WSL available18911MB,swap0. No credit action.
- Frozen protocol_residual_v1.md; new residual module, two tests(PASS), capture
  wrapper and prediction runner. Existing reward/actions/routes untouched.
- Executed python scripts/run_h21_residual_trace.py:907/908/909,2workers,3/3PASS.
  Child seconds20.308/20.103/24.376 excluding hash/checkpoint preparation.
- Executed timeout600 python scripts/run_h21_residual_prediction.py --source
  outputs/behavior_signal_summary/dbh_h21/residual_trace_v1 --network
  data/raw_data/changsha4x4/changsha4x4.net.xml --output
  outputs/behavior_signal_summary/dbh_h21/residual_prediction_v1.
- Pipeline62.360s,two5epoch fits,200448train/100224eval rows;passed=false.
- Extended arithmetic checker optional --evaluation-seed(default905 preserved),
  ran --evaluation-seed909:11/11PASS,0refits. Final Python processes empty.
- Cumulative H21simulations5,model fits4,policy updates0. No acceptance success.
  Next training-only service-event availability evidence, not another blind sweep.

# 2026-09-15 B22 screen analysis and safety diagnosis

- Verified the frozen baseline screen at COMPLETED24/RUNNING0/PENDING0/FAILED0,
  no live controller or child process, and zero harmful-log matches. Added a frozen
  analysis protocol, analyzer and tests; three analysis tests passed.
- Screen integrity passed. Shared-PPO-LC led efficacy with queue 9.54520 and common
  dimensionless delay 0.309532 versus PPO 12.01377 and 0.339595, corresponding to
  20.5479% and 8.8525% mean improvements. Shared final-test teleports were 7/3/4,
  so safety eligibility was 0/3 and the strongest baseline remained unconfirmed.
- Froze and ran the offline congestion/safety audit. Its first execution compared
  teleport-start events against unique decision vehicles and failed; no source data
  were changed. Corrected audit distinguishes both quantities and reconciled all
  2032 event starts. Six combined analysis/audit tests passed.
- Froze and ran a 12-run checkpoint-only diagnostic replay for FixedTime,
  MaxPressure, PPO and Shared-PPO-LC over seeds1111-1113, three workers, no fitting.
  All12 exact replay checks passed;125/125 explicit warnings parsed. Cause analysis
  found only SUMO yield-timeout reasons, all mapped to left-turn connections from
  lane index2. One cause-analysis test passed. No training or controller process
  remained after replay.

# 2026-09-15 B22 Shared-PPO-LC independent confirmation launch

- Account-wide usage check before launch showed 63% short-window and 43% weekly
  remaining; these counters are not task-specific cost. WSL had about18.9GB
  available memory, swap0 and low GPU load before preparation.
- Froze protocol_shared_confirmation_v1.md before execution: PPO versus
  Shared-PPO-LC, fresh seeds1121/1122/1123,200episodes,3600 simulation seconds per
  episode plus a3600-second final test, six runs, three workers. Fixed OD, departure
  times, route paths, actions, reward and common metric definitions are unchanged.
- Added a hash-registered runner, explicit resume path, exclusive controller lock,
  deterministic background launcher and two matrix tests. Tests and Python/
  PowerShell syntax checks passed. The first encoded-command background wrapper
  attempt left no process or output; no run was claimed. Direct Start-Process launch
  then succeeded.
- Structured pre-run check passed all six matrix/hash/boundary checks. At15:32:01
  +08:00 controller WSL PID333 launched PPO seeds1121-1123 as child PIDs424/423/422;
  Shared seeds remain pending. Per-run states are RUNNING3/PENDING3/COMPLETED0/
  FAILED0, harmful-log matches0, WSL available memory15489MB and swap0. The global
  CSV remains at initialization until the first completion; per-run status.json is
  the authoritative live source. No efficacy or safety conclusion is available yet.
- Added the completion analyzer after launch; it is outside the registered runtime
  hash set and cannot affect training. Six confirmation runner/analyzer unit tests
  passed. The analyzer separately reports the dual10% target while applying only
  the preregistered baseline-confirmation gates. The existing heartbeat was updated,
  not duplicated, to monitor every two hours and analyze only after6/6 completion.
- At15:38 the three PPO runs had each reached episode2/200, used about98% CPU each,
  with GPU2472/16303MB at3% utilization and no harmful log match. Estimated total
  remaining wall time is approximately9-11hours from matched50-episode measurements.

# 2026-09-15 B22 confirmation parallelism request

- User authorized increased parallelism. Live audit found PPO seeds1121/1122/1123
  at episodes140/149/141, three healthy children, harmful-log matches0, WSL
  available memory13439MB,swap0,GPU2477/16303MB. Shared runs remained pending.
- No extra worker was launched. The frozen confirmation protocol explicitly limits
  execution to three workers and forbids sidecars. In addition, the active controller
  has already submitted all six futures; an external child could be claimed again
  when a PPO future finishes. Keeping max3 preserves the registered execution and
  prevents duplicate logs/outputs. A future separately registered batch may use six
  workers if its pre-run resource and comparability audit passes.

# 2026-09-15 B22 confirmation infrastructure recovery 1

- At19:50 the Windows controller host and every WSL child were absent. There was no
  controller traceback and harmful-log matches remained0. PPO1122 had completed
  normally and passed engineering/safety checks. PPO1121 stopped at193/200,
  PPO1123 at194/200, and Shared1121 before its first completed episode.
- Classified as stale-controller infrastructure interruption, not method failure.
  Wrote recovery_audit_20260915_1950.md. Moved all three partial run metadata and
  output trees into recovery_backup_20260915_1950; nothing was deleted. Restored
  the registered runtime config paths exactly and reset only incomplete runs.
- Recovery hash/pre-run validation passed. Relaunched the existing runner with
  `--resume --max-parallel 3`; PPO1122 was skipped. Controller PID438 and child
  PIDs447/448/449 now run PPO1123, PPO1121 and Shared1121. Status is COMPLETED1/
  RUNNING3/PENDING2/FAILED0. No scientific metric is interpreted mid-batch.

# 2026-09-16 B22 Shared-PPO-LC confirmation completed and rejected

- The recovered controller completed all six registered runs. Final status is
  COMPLETED6/RUNNING0/PENDING0/FAILED0, with no live controller/child process and
  zero harmful-log matches. All six runs passed engineering checks; registered
  hashes, seeds, duration, action shape and only-signal-control boundaries passed.
- Ran the preregistered analyzer once. Integrity PASS. PPO means were queue
  9.13472222, dimensionless delay0.29274004, travel time356.47742 and throughput
  8821.3333. Shared-PPO-LC means were9.16487269,0.29375581,356.38726 and8821.6667.
- Shared improvements versus PPO were queue -0.330064% and delay -0.346988%; paired
  wins were1/3 for each. Shared final-test teleports were1/1/0, so safety passed1/3.
  Travel-time degradation was -0.025292% and throughput loss -0.003779%.
- Decision: NO_SAFETY_CONFIRMED_STRONGEST_LEARNED_BASELINE. The dual10% target is
  false, strongest_baseline_confirmed=false, and the bounded Shared rescue branch
  stops. Four analyzer unit tests passed. No seed was removed/replaced; no new
  experiment, method retuning, Word output or unsupported claim was started.
- Deleted heartbeat automation `b22-strongest-baseline-screen` because its bounded
  confirmation and analysis objective is complete; no duplicate monitor remains.

# 2026-09-16 B23 expanded learned-baseline audit and screen launch

- Audited deferred baselines after B22. FRAP/MPLight have incompatible hard-coded
  eight-phase definitions for the repaired four-action network; CoLight dependencies
  are absent; SAC lacks a matched reproducible configuration and changes reward
  scaling. MAPPO, MA2C and MADDPG were selected for bounded compatibility checks.
- Ran compatibility smoke v1 with seed1201. A post-run checker error searched for
  travel time/throughput in the common block; an independent saved-artifact audit
  corrected this without rerunning. All three methods updated parameters and emitted
  16-by-4 actions, but smoke teleport counts made safety ranking unauthorized.
- Ran a ten-episode diagnostic on seed1202. All four methods completed, but PPO,
  MAPPO, MA2C and MADDPG had 359/341/401/390 final-test teleport starts. Postmortem
  found that generated aliases in `model.name` had bypassed native multi-agent
  linking; MADDPG also made zero updates under its inherited update interval. The
  diagnostic is retained as configuration-invalid and excluded from ranking.
- Corrected linked smoke v2 on seed1203 restored native model names while keeping
  unique output aliases. MAPPO/MA2C/MADDPG each recorded 16 link calls, nonzero
  optimizer steps, changed parameters, finite metrics and unchanged input hashes.
  Six linked-smoke tests passed in the accumulated B23 test suite.
- Froze `experiments/b23-expanded-baselines/protocol_screen_v1.md`: PPO, MAPPO,
  MA2C and MADDPG; fresh paired seeds1211-1213; 50 episodes; 7200 world steps per
  episode and test; maximum six workers. MADDPG update interval1024 was registered
  before execution because the shipped omission otherwise prevents finite-budget
  learning. Twelve unique configs/logs/outputs and all boundary/hash checks passed.
- At08:35:04+08:00 launched the registered screen with six workers. Initial active
  runs are PPO and MAPPO seeds1211-1213; MA2C and MADDPG remain pending. WSL
  controller PID333, child PIDs430-435, Windows launcher PID41092. After launch,
  available memory12178MB, swap0, GPU3201/16303MB and harmful-log hits0. Account-wide
  Codex remaining was45% in the five-hour window and23% weekly; this is not a task
  cost measurement. No efficacy conclusion is interpreted while the batch runs.
- Before any final-test result existed, froze the separate analysis protocol and
  added a read-only analyzer. It requires all12 runs, all seeds, matching registered
  hashes, finite common metrics and clean logs. Candidate advancement requires
  lower mean queue and dimensionless delay than paired PPO, at least2/3 wins on
  each, travel-time and throughput costs no greater than1%, and total final-test
  teleports no worse than PPO. The dual10% target is reported but not forced.
  Nine B23 runner/link/analysis tests passed. All six active runs reached episode1,
  controller/children remained healthy and harmful-log hits remained0.

# 2026-09-16 B23 expanded baseline screen completed

- Verified 12/12 COMPLETED, RUNNING0/PENDING0/FAILED0, no live controller or child,
  harmful-log hits0, WSL available18844MB and swap0. Every run reached episode50
  and retained its final test artifact.
- Re-ran the five frozen analyzer tests and executed the analyzer once. Integrity
  PASS; no seed or method was removed. PPO means were queue12.58454861,
  dimensionless delay0.33888772, travel time371.11762 and throughput8746.67.
- MAPPO/MA2C/MADDPG queue improvements versus PPO were -145.516%/-563.994%/
  -563.077%; delay improvements were -16.977%/-48.659%/-48.168%. Every candidate
  had0/3 paired queue wins and0/3 paired delay wins, exceeded the one-percent
  travel/throughput guardrails and had more final-test teleports than PPO.
- Decision `NO_CANDIDATE_ADVANCED`; PPO is the current reproduced comparator for
  the audited set, without a global-optimality claim. No 200ep confirmation is
  authorized for MAPPO, MA2C or MADDPG. Next direction is a single minimal
  phase-aligned behavior residual added to PPO, not another broad architecture.

# 2026-09-16 B24 phase-aligned behavior residual smoke and screen launch

- Froze `experiments/b24-ppo-phase-behavior-residual/protocol_v1.md` before the
  efficacy screen. The candidate adds only a shared width-16 phase-wise behavior
  residual to the local PPO actor logits. Its final layer is zero-initialized; the
  critic, PPO loss, reward, action definition, OD, departures and route paths are
  unchanged. Direct SUMO vType counts make this a controlled oracle upper-bound.
- Added the agent/config plus focused tests. Seven accumulated B24 tests pass,
  including exact initial PPO equivalence, critic behavior-independence, residual
  gradient flow, smoke parsing and the frozen formal matrix. Python compilation
  passed in the `tc_cu128` environment.
- Ran the paired seed1230 smoke: PPO and PBR-PPO each completed one train episode
  and final test with 128 optimizer steps and changed parameters. The candidate
  diagnosed all 16 intersections, observed all behavior labels, produced
  action-nonconstant features and nonzero residuals at all ranks, and recorded no
  type-reconciliation failure. Smoke metrics were identical by design and were not
  used for ranking.
- Prepared the paired 50-episode screen for seeds1231-1233. The pre-run audit passed
  all run-count, pairing, uniqueness, boundary and hash checks. Launched six workers
  through one controller: WSL controller PID336 and child PIDs433-438, Windows host
  PID35804. All six authoritative per-run states are RUNNING. Initial logs confirm
  only-signal control, fixed S4 route and disabled behavior reward. WSL available
  memory was11785MB, swap0 and harmful-log hits0 after launch. No efficacy result is
  interpreted until all six runs complete and the frozen analyzer executes.

# 2026-09-16 B24 screen completed and rejected

- Verified COMPLETED6/RUNNING0/PENDING0/FAILED0, all engineering checks true,
  episode50 reached in every log, harmful-log hits0 and no residual controller or
  child. Post-run WSL available memory was18859MB, swap0 and GPU1175/16303MB.
- The first analyzer command used direct script execution and failed before reading
  results because Python did not place the repository root on `sys.path`; no output
  data or registered file changed. Re-executed the same frozen analyzer unchanged
  as `python -m scripts.analyze_b24_phase_behavior_screen`, which completed once.
- Integrity PASS, including hashes, all seeds, finite common metrics, clean logs and
  behavior mechanism checks. PPO means: queue12.36956019, dimensionless delay
  0.33897756, travel time372.81645, throughput8765.33, final-test teleports106.
  PBR-PPO means: queue14.25729167, delay0.34224562, travel time375.04300,
  throughput8528.33, teleports159.
- Candidate improvements were queue -15.261104% and delay -0.964093%; paired wins
  were2/3 and1/3. Travel-time cost0.597225% passed its guardrail, while throughput
  loss2.703833% and worse teleports failed. Seed1233 queue degraded44.789951%.
  Decision `STOP_B24_CANDIDATE`; the dual10% target is false and no 200ep run is
  authorized. Next action is an outer-loop action-value/information review before
  registering any new behavior-control candidate, not another blind architecture.

# 2026-09-16 B25 phase-vType action-value audit completed and rejected

- Froze `experiments/b25-phase-vtype-action-value-audit/protocol_v1.md` before
  analysis. The audit performs no simulation or policy update. It reuses the H20
  96-outcome counterfactual dataset, trains on seeds831-833 and treats previously
  inspected seeds841-843 as exploratory only. Exact per-phase vType counts are
  reconstructed from captured vehicle IDs, route-file types, network connections
  and the validated H20 phase map.
- Two focused tests and Python compilation passed. The first module invocation
  continued beyond the shell tool's 30-second return; process inspection confirmed
  it was still running, so no duplicate was started. It completed once and wrote
  the hash-registered audit output.
- All96 reconstructed action rows reconciled exactly, with16 rows per simulator
  seed and finite predictions. The candidate reduced held-out MAE by3.478271%,
  from1.89289433 to1.82705434, passing the registered2% prediction threshold.
- It nevertheless selected exactly the same action as the traffic-only model for
  all12 evaluation decisions. Mean action regret was identical on seeds841,842 and
  843; regret improved on0/3 seeds. Decision
  `STOP_PHASE_VTYPE_ACTION_VALUE_BRANCH`. No fresh validation and no PPO training
  are authorized. Next hypothesis is limited to head-of-queue vType-derived startup
  and service-potential features; broad composition fusion remains closed.

# 2026-09-16 B26 head-of-queue service-value audit completed and rejected

- Froze the B26 protocol before implementation. The candidate uses only vTypes of
  up to three slow vehicles per served incoming lane within80m of the stop line,
  including lane-leader shares and a controlled-profile accel/tau service index.
  It preserves the H20 split and performs no new simulation or policy update.
- Added two focused tests; the accumulated B25/B26 suite passed4/4 and both scripts
  compiled. As in B25, the audit exceeded the shell tool's30-second return but was
  confirmed live and not restarted; it completed exactly once.
- Integrity passed for96 rows. Forty-one rows had a nonempty service set, all
  selected vehicles reconciled to the served phase and known route-file vTypes,
  and all predictions were finite. Held-out MAE improved9.517889%, from1.89289433
  to1.71273074.
- The candidate changed only seed842/rank10 from action0 to action1, removing that
  decision's0.58 queue-change regret. Mean regret improved on seed842 only and was
  identical on seeds841 and843. The2/3 regret gate failed; decision
  `STOP_HEAD_QUEUE_SERVICE_VALUE_BRANCH`. No fresh validation or PPO training is
  authorized. Registered B27 as the final reuse of touched evaluation seeds: test
  whether this service feature adds value above causal observed acceleration
  history, then retire the dataset from feature proposal.

# 2026-09-16 B27 final touched-seed audit completed; B28 pivot registered

- Implemented B27 exactly after its protocol was frozen. The control and candidate
  both receive current phase traffic, phase flags, history availability and the
  causal acceleration mean/std/deceleration share. Only the candidate's six
  reserved slots receive the unchanged B26 service features. Six accumulated
  B25-B27 tests and compilation passed before the single execution.
- The process exceeded the30-second shell return, was not duplicated, and completed
  once. All96 rows and finite predictions passed. Protocol and script hashes in the
  output match current files. An independent CSV calculation reproduced MAE and
  all per-decision/per-seed regrets exactly.
- Held-out MAE improved11.960045%, from1.79669760 to1.58181176. Regret improved only
  on seed842 (1.281667 to1.253333), worsened on seed841 (0.926250 to1.135833) and
  seed843 (0.474583 to0.497500), and failed the degradation guardrail on seed841.
  Decision `RETIRE_H20_FEATURE_PROPOSAL_DATASET_AND_PIVOT`; no fresh validation or
  PPO training is authorized from B27 and seeds841-843 are retired.
- Completed the required outer-loop assessment. The evidence supports predictive
  behavior signal but not stable action ranking. Registered B28 before any code:
  fresh seeds1311-1313, all16 intersections, fixed behavior-adjusted service prior
  on unchanged PPO logits, paired60-second network counterfactuals and no policy
  update. This directly addresses the prior single-intersection limitation.
- Account-wide five-hour/weekly remaining capacity was approximately25%/10%; the
  latter is below the user's15% threshold. B28 implementation and simulation are
  held until the weekly reset at2026-09-21 08:53:51+08:00. No run.py/controller or
  experiment process remains, and no high-cost task was launched.

# 2026-09-21 B28 static compatibility audit passed; simulation held

- After the registered reset time, attempted to read account-wide usage limits.
  The usage-limit capability is not available in this runtime, so current weekly
  remaining capacity is unknown and is not inferred from the stale state record.
- Added a read-only, fail-closed audit script and two focused tests. Both tests and
  Python compilation passed in the `tc_cu128` environment. The audit executed once;
  a second invocation refused to overwrite its three outputs and the decision hash
  remained unchanged (`ffb4164e5515774d088721896673acacaa6293d564ba3300b796de7e78a0aee3`).
- Decision `PASS_B28_STATIC_COMPATIBILITY`: 15/15 registered critical hashes match;
  48/48 epoch-200 PPO checkpoints are present, use one common schema and strictly
  load into current PPO actor/critic classes; the repaired S4 network exposes 16
  signalized intersections with four green actions each; route equivalence remains
  PASS and signal-only boundaries remain enabled.
- Preserved the historical seed1121 warning (one final-test teleport, not
  safety-eligible) without dropping the seed. Fresh B28 safety guardrails remain
  mandatory. No simulation, policy update, PPO training or result interpretation
  was performed.
- WSL inspection found no experiment/controller process, approximately18858MB
  available memory, zero swap use and 1020/16303MB GPU memory. Because weekly
  capacity cannot be verified above15%, the frozen all-16-intersection prior is not
  implemented or launched yet. Next action is implementation plus tests and fresh
  seeds1311-1313 only after the resource gate can be verified.

# 2026-09-21 B28 fresh counterfactual completed and direction closed

- After an explicit user instruction to continue, implemented the already frozen
  prior without modifying PPO, reward, action space, OD, departures or route paths.
  The implementation computes per-phase pressure and B26 service index at all16
  intersections, standardizes `pressure*(service_index-1)` within each intersection,
  and adds the fixed coefficient0.25 to PPO logits at one registered decision time.
- Compilation and eight focused tests passed. Registered exactly30 unique branches,
  staged and hash-verified all480 checkpoint copies, and used fresh simulator seeds
  1311-1313. Initial WSL resources were18903MB available, swap0 and GPU1011/16303MB;
  the controller retained max_parallel2.
- The first pair failed after its60 s horizon because two boundary flags were read
  from nonexistent World attributes instead of the registered YAML settings. Both
  paired failure logs and snapshots were preserved. A documented local recovery
  changed only the audit read path, reran all8 tests, updated the registration hash,
  and kept every scientific parameter frozen.
- The recovered smoke matched pre-action state hashes, collected120 samples per
  branch, preserved all routes and changed2/16 actions. The full batch then reached
  COMPLETED30/RUNNING0/PENDING0/FAILED0 with no harmful hit in authoritative logs.
- Independent analysis retained all15 pairs. Integrity and safety passed. The prior
  changed actions in5 pairs. Queue improved from95.45388889 to95.16222222
  (0.305558%); dimensionless delay changed from0.2546473590 to0.2545740246
  (0.028798%). Paired medians were0% for both, and dual-metric wins were1/3 seeds.
- Decision `FAIL_B28_CLOSE_FIXED_BEHAVIOR_PRIOR_DIRECTION`. The dual10% target is
  false. No PPO smoke, short screen or long training is authorized. Seeds1311-1313
  are retired from future proposal/tuning, and a bounded stop report preserves the
  negative result and requires a separately registered new hypothesis for any
  future work.

# 2026-09-22 H21 service-event availability audit failed; family closed

- Reviewed H21 before any new model work. Both prior H21 predictors had failed
  their frozen held-out gates, and the registered next bounded step was a training-
  only audit of whether measurable startup/headway events actually exist.
- Registered `protocol_service_event_availability_v1.md` before implementation.
  It fixed0.5s sampling,80m/0.1m/s queued eligibility,5s causal windows, per-type
  coverage, within-movement strata and repeatable Calm-versus-Aggressive direction
  gates. Seed909 and all retired H20/B28 evaluation seeds were excluded.
- Added the read-only audit and four tests; compilation and4/4 tests passed. The
  one execution parsed existing907/908 traces only in42.4s, with zero simulation,
  model fits or policy updates and unchanged source hashes.
- Retained1,291 events on907 and1,257 on908, covering all16 intersections. Startup
  counts and headway counts passed for all types. Calm/Aggressive pooled headway
  medians were3.5/3.0s on both seeds, with favorable direction in5/6 and7/9 eligible
  movement strata.
- The frozen gate failed because headway strata counts6/9 were below16 and all
  startup medians collapsed to0.5s for every type, yielding no resolvable startup
  ordering. An independent audit reproduced all counts/medians, verified hashes
  and confirmed seed909 was not read (28/28 checks).
- Decision `FAIL_CLOSE_H21_OBSERVATION_HISTORY_SERVICE_EVENT_FAMILY`. No new H21
  fit or controller is authorized. Current research enters a bounded stop: fresh,
  finer-grained decision-time service instrumentation is required before proposing
  another behavior-aware controller, and the dual10% control target remains unmet.

# 2026-09-22 bounded research stop recorded

- Verified that no `run.py`, controller or SUMO process was active. WSL reported
  approximately18820MB available memory, zero swap use and993/16303MB GPU memory
  use; the stop is therefore based on evidence, not resource exhaustion.
- Consolidated the independently audited B28 control failure and H21 measurement
  failure into `outputs/behavior_signal_summary/bounded_research_stop_20260922.md`.
  No simulation, fit, training, reward/action/route change or seed substitution was
  performed during this closure step.
- Set project status to `bounded_stop_no_behavior_control_candidate_authorized`.
  Reopening requires a separately frozen finer-grained service measurement protocol
  and fresh untouched seeds before any new controller architecture is considered.
- Deleted the obsolete `monitor-b24-ppo-behavior-screen` heartbeat after confirming
  that it still contained the pre-B28 prompt. No recurring job remains authorized
  to restart the closed B24-B28/H21 directions.

# 2026-09-22 H22 high-resolution mechanism measurement and replication

- Froze `protocol_v1.md` before implementation:0.1s physical step,20s decisions,
  3s strict yellow, balanced controlled-synthetic vTypes, fixed OD/departures/route
  edges, seeds1401/1402 and untouched replication seed1403. No controller or
  training could be authorized by the measurement alone.
- Added read-only raw signal/queue/crossing instrumentation, a separate event audit,
  independent arithmetic audits and five focused tests. Compilation and5/5 tests
  passed in WSL `tc_cu128`.
- Preserved two pre-measurement engineering failures. The first real smoke stopped
  before trace collection because500 phase-discovery ticks represented only50s at
  the new step and exposed two actions. Direct SUMO inspection confirmed four
  phases; recovery preserved the historical250s physical discovery horizon without
  changing the rollout. The first formal command then failed before seed staging
  because repository root was absent from `sys.path`; recovery changed only import
  setup and wrote to a new output directory.
- Recovery smoke completed600/600 ticks. Formal seeds1401/1402 completed in parallel
  in218.08/218.09s, each18,000 ticks and1,800s, with zero failed runs and no active
  process afterward. Checkpoints and registered hashes matched; collision count and
  direct green-transition violations were zero; teleport fractions were0.040% and
  0.020%; harmful log hits were zero.
- The frozen audit retained9,307 events and passed both seeds. Calm/Neutral/
  Aggressive startup medians were1.0/0.9/0.8s. Headway medians were3.0/2.6/2.4s.
  Same-movement startup/headway strata were81/79 and86/74, with Aggressive lower in
  95%-100%. Independent audit matched12 published fields and all registered hashes.
- Only then ran untouched seed1403 once. It completed18,000 ticks in215.40s and
  independently passed on4,686 events, with startup1.0/0.9/0.8s and headway
  2.9/2.6/2.4s. No model fit or policy update occurred in any H22 run.
- Status advances only to action relevance. H22 does not meet the dual10% control
  criterion and does not authorize PPO training. Next is a separately registered
  simple required-green-time prior using fresh, untouched counterfactual seeds.

# 2026-09-22 H23 required-green-time action relevance failed; bounded stop restored

- Registered the full H23 protocol before implementation. H22 mechanism-seed
  medians fixed startup/headway seconds at1.0/3.0 Calm,0.9/2.6 Neutral and0.8/2.4
  Aggressive. Per-lane required green used the leader startup plus follower
  headways; phase demand and PPO logits were fused by equal stable Borda ranks,
  with no learned or tuned coefficient.
- Added the isolated prior, paired runner, frozen-gate analyzer, independent raw-
  artifact audit and eight focused tests. The first expected-value assertion was
  corrected before simulation; H23 plus B28 regression tests then passed16/16.
- Preserved a pre-tick smoke failure caused by mismatched copied flowFile metadata.
  Recovery changed only metadata to the already registered balanced route and
  completed2/2 branches with matched state hash,40/40 samples, zero safety events,
  zero route mismatch, fixed signal-only boundaries and no harmful log hit.
- Ran exactly30 formal branches with max_parallel3 on fresh seeds1501-1503 and
  times600/900/1200/1500/1800s. COMPLETED30, FAILED0; no process remained. Two
  postprocessing import/interface failures were preserved and fixed without
  changing or rerunning raw simulations.
- Independent audit verified all fixed hashes, staged checkpoints,240-sample raw
  timeseries means, pre-action pairs and published arithmetic. Pair integrity
  passed. Safety failed because the seed1501/time1800 candidate had one teleport
  start while its baseline had zero.
- Candidate action coverage was9/15 pairs with median1/16 intersections. Global
  queue improvement was-0.090847% and dimensionless delay improvement-0.366473%;
  paired medians were0% and dual-metric seed wins0/3. The frozen2% promotion gate
  and descriptive dual10% benchmark both failed.
- Decision `FAIL_H23_CLOSE_REQUIRED_GREEN_TIME_FUSION`. Seeds1501-1503 are retired.
  No behavior-neutral ablation, PPO smoke, training, new policy, or optimality claim
  is authorized. The project returns to a bounded evidence stop rather than
  escalating architecture complexity without demonstrated action value.

# 2026-10-04 H24 literature-driven bounded redesign

- Followed the latest human request to redesign beyond PPO. Read current research
  state/failures and real WSL process/resource state, not historical process claims.
  Before edits supplied the required repository/entry/config/risk scan. Actual
  research repo is LibSignal-master; no Git repository was initialized.
- Searched primary 2024-2026 proceedings, author manuscripts and publisher/author
  metadata; saved verified source links and adoption/exclusion reasons in
  `experiments/h24-literature-driven-network-control/literature_review.md`.
  New H24 hypothesis: behavior-conditioned conserved network rollout improves
  phase action value beyond the identical neutral rollout. Old closed directions
  and retired selection seeds remain closed; no efficacy guarantee was made.
- Froze `protocol_v1.md` and settings before H24 simulation: engineering1600,
  paired screen1601-1603, reserved independent1701-1705 unread; native MP,
  neutral N-MPC and BH-NMPC. Fixed16 intersections,0.5s ticks,10s phase decisions,
  3s yellow,30s horizon,145 bounded rollout evaluations/decision on this network.
  Service medians use H22 mechanism seeds only; perfect synthetic style access
  is explicitly an upper-information setting, not field calibration.
- Added isolated model, tests and locked controller. WSL compilation passed;
  original unit suite12/12 passed. First smoke ran3 methods at600s each. MP
  passed; predictive runs failed reward-algebra compatibility, despite valid
  physical timing, phases, boundaries, routes, final metrics and relative safety.
  Preserved original registration, hashes and logs in `dbh_h24/smoke_v1`.
- Diagnosed the mismatch from code, not efficacy: reward uses waiting-history
  vehicles and next-signal detection, whereas model state uses stopped/full-lane
  counts. Registered `engineering_recovery_v1.md` before new simulation and added
  separate recovery files. Unchanged original reward/world/action/core retained.
  The recovery holds the current detector/history offset within the prediction
  horizon; future reward accuracy remains an unvalidated approximation.
- Original plus recovery unit tests26/26 passed. Reused the valid MP engineering
  smoke only after protected-input hashes and normalized configuration matched;
  reran only two repaired predictive smoke controllers. Both passed in22.93/22.91s.
  Recovered smoke audit passed3/3, including60 raw10s samples each and zero updates.
- Commands: `python -m unittest tests.test_h24_network_predictive_control
  tests.test_h24_network_predictive_control_recovery1 -v`; `python
  scripts/prepare_h24_smoke_recovery1.py`; `python -u
  scripts/run_h24_network_predictive_control_recovery1.py --stage smoke --all
  --resume --max-parallel 2` in WSL tc_cu128, SUMO_HOME=/usr/share/sumo.
- Launched only the frozen9-run screen: same recovery runner `--stage screen
  --all --max-parallel 2`. Not a200ep training batch; no optimizer update is
  allowed. Controller/per-run fcntl locks, unique output/logs, atomic status and
  protected input hashes are enforced. Decision follows all retained seeds.
- Resource snapshot before launch: WSL available18875MiB (about18.43GiB),
  swap0; GPU1443/16303MiB. Latest account-wide capacity: five-hour
  remaining71%, weekly77%, reset epochs1791115053/1791598087. These are shared
  account readings, not an exact task fee. No reset credit or purchase was used.

## H24 completion, independently reproduced failed behavior gate

- Frozen screen completed9/9,FAILED0,no optimizer steps. All16 phase actions,
  fixed core/reward/world/metric/network/route hashes and signal-only boundaries
  passed. Each run retained180 boundary records over1800s. Native MP wall time
  32.79-35.14s/run; predictive controllers56.17-59.10s/run. Max_parallel stayed2.
- Before inspecting outcome values, documented analysis arithmetic and a code-
  discovered metric limitation: inherited lane_waiting_count is detected positive
  waiting history, not strict current stopped queue. Kept its frozen values and
  labelled them a legacy queue proxy. No retrospective metric switch. Delay
  remains dimensionless speed loss. Requested departures/routes unchanged by
  hash; actual insertion differences are recorded separately.
- Added descriptive analyzer,4 analysis gate tests and an independent standard-
  library raw auditor. Analysis tests4/4 passed. Ran `python
  scripts/analyze_h24_network_control.py` then `python
  scripts/audit_h24_network_control_independent.py`; the latter passed253 checks
  and independently reproduced the failed efficacy gate.
- Aggregate N-MPC vs MP: queue proxy+9.402372%,delay+13.274147%,travel+1.752804%,
  throughput+0.326740%,dual wins3/3. BH vs MP:+9.194511%/+12.840994% primary
  proxy gains,dual wins3/3. BH vs neutral:-0.229434%/-0.499451%,dual wins1/3.
  No significance/optimality or final10% claim. Allseed results/std/raw paths
  retained in `screen_v1_recovery1`.
- Safety: collisions0 allruns; teleport starts MP1/4/3,neutral1/0/0,behavior0/0/0.
  Relative safety and native travel/throughput guardrails passed. Fixed2% dual
  benefit plus2/3 dual-win behavior promotion did not pass. Decision
  `FAIL_H24_CLOSE_V1`, not an engineering/controller/resource failure.
- Wrote model definition, summary report, failure audit and next-step record.
  Closed BH v1 without changing its service profile, horizon, solver, seeds or
  gates. Retain neutral predictive backbone only as an unqualified candidate.
  Next distinct task needs a preregistered physical-queue/strong-baseline audit,
  not another behavior module or immediate200ep training. Reserve1701-1705 unread.
- End-of-batch actual check: no H24/run.py simulation/controller processes; only a
  transient Conda shell hook. WSL available18879MiB,swap0;GPU1435/16303MiB,4%.
  Last account-wide remaining capacity64% five-hour/76% weekly; these changed
  from96%/81% early in this turn, not attributable as exact per-task token costs.
  Existing deleted obsolete automation was not restarted. No Word/PDF/manuscript.
- Final independent-audit extension also reproduced raw cumulative safety counts,
  monotonic counters, all16 legal actions, runtime boundary flags and paired
  initial-state hashes. It passed310/310 checks without changing any result/gate.
  Final combined unit command passed30/30 in0.052s. No simulation was rerun.

# 2026-10-04 H25 ordered queue-prefix behavior redesign

- Latest human authorization asks to redesign the behavior module because the
  neutral backbone improved over MP while the behavioral variant did not. Kept
  H24 failed/closed. Read actual state/findings/logs,real WSL process/resources
  and account shared limits. No historical process claim was used as status.
- Identified code-level coarse averaging,not established causal attribution.
  Reviewed primary adaptive-MPC2025 author preprint and TRC2025 uncertain mixed-
  flow optimization metadata;adopted prediction-relevance testing,not trajectory
  control or theoretical guarantees. Saved source status/links in H25 rationale.
- Supplied required repository entry/config/change/risk scan before edits.
  Froze `experiments/h25-prefix-behavior-service/protocol_v1.md`:fresh engineering
  seed1610;shadow prediction1611/1612;conditional screen1621-1623. Selection seeds
  1601-1603 and final reserve1701-1705 remain unread for new model selection.
- Added a prefix-cohort service extension,typed current arrivals and read-only
  crossing/physical-queue diagnostics. Reused the frozen neutral planner,storage,
  topology,turn-share and reward algebra. No vehicle setter,future-demand input,
  optimizer step or original reward/action/world/core edit. All16 intersections.
- First23 tests passed. Expanded fixture test failed because its mocked base
  returned a subclass rather than actual NetworkSnapshot;fixed mock before any
  simulation. Combined29 tests then passed. No seed/result was deleted or tuned.
- `python -u scripts/run_h25_prefix_behavior_control.py --stage smoke --all
  --max-parallel 2` completed2/2,zero collisions/teleports,30 intervals each.
  Wall14.977/21.867s;all-neutral rollout maxerror0;stylemass<6.67e-15;physical
  count vs SUMO halting difference0. Smoke is engineering-only,no efficacy choice.
- Launched `python -u scripts/run_h25_prefix_behavior_control.py --stage prediction
  --all --max-parallel 2`:two fresh1800s neutral-acting trajectories with paired
  shadow predictions. Preserved all forecast/crossing/exclusion records. Controller
  and run locks,atomic status,unique logs/hashes enforced;screen still unauthorized.
- Actual pre-launch WSL available18879MiB,swap0. Latest account-wide remaining
  37%five-hour/72%weekly;reset epochs1791115053/1791598087. These are shared limits,
  not per-task cost. No credit redeemed;obsolete deleted monitor not revived.

## H25 completion and bounded scientific failure

- Prediction completed2/2,executionFAILED0,1800s/3600ticks/180 intervals each,
  wall66.203/66.207s,max_parallel2. All engineering checks passed. Only the
  frozen neutral planner acted;typed prefix predictions remained shadow-only.
- Ran `python scripts/analyze_h25_prefix_prediction.py --stage prediction` and
  `python scripts/audit_h25_prefix_prediction_independent.py --stage prediction`.
  Saved all per-seed/pooled errors and failed gate. Independent raw-label,
  action/eligibility/clock/queue/hash arithmetic audit1867/1867 PASS.
- Service coverage963/966 lane-intervals/all16 owners each;queue sample count
  8914/8845. Pooled service MAEneutral0.6808031264,prefix0.7482384256,error reduction
  -9.90525699%. Both seeds worse. Queue MAEneutral0.5464336609,prefix0.5574131426.
  All registered numerical prediction gates failed;no parameter/seed tuning.
- Added an independent post-run label/safety auditor outside the frozen dependency
  set,without modifying any frozen script or gate. `python
  scripts/audit_h25_labels_postrun.py` passed41/41;no duplicated confirmed
  vehicle-source crossings,all16 phases valid,cumulative safety/counts coherent.
- Neutral prediction collisions0;teleports1/0. Kept one teleport exclusion and
  22619/22846 unconnected transitions. Physical halting agreement0difference,
  neutral-limit error0,stylemass<=1.25e-14. No candidate-control effect inferred.
- Decision `FAIL_H25_CLOSE_V1`. Closed this registered module;retired1611/1612;
  did not stage/run1621-1623 or touch1701-1705. Saved summary,failure audit and
  a proposed separate model-identifiability/physical-baseline next question.
  No method success,dual10%,global-optimum,journal guarantee,training or Word.
- Actual after-run process check foundno run.py/H25 controller/child. WSL
  available18790MiB,swap0. Latest account remaining35%short/72%weekly with unchanged
  reset epochs;shared-account consumption is not an exact task charge. No
  duplicate automation or credit purchase/redemption. Frozen code/input hashes
  remain intact after post-run records;all failed/negative artifacts preserved.

## H26 parameter applicability registration and engineering smoke

- 2026-10-04 human requests parameter validation before behavior correction.
  Read research-state/findings/log and actual WSL processes;none running at entry.
  WSL available18861MiB,swap0;max_parallel2,not host40GB assumptions.
- Froze `experiments/h26-service-parameter-applicability/protocol_v1.md` before
  implementation/data:smoke1630;calibration1631/1632;holdout1633/1634,1800s each.
  Exactly two same-data median fits;no tuning/clamping/style-order enforcement.
  Require heldout eventheadway gain>=5%,startup non-worse,next10s servicecount
  gain>=5% and non-worse eachseed,physicalqueue non-worse,coverage and raw audit.
- Added isolated read-only raw service/snapshot collection,one-pass fit and
  offline validation,stdlib independent auditor and five new tests. Original
  controller,world,route,vTypes,objective,reward/action files remain untouched.
  `python -m unittest tests.test_h26_service_parameter_validation
  tests.test_h25_prefix_behavior_control tests.test_h25_prediction_gate`:20PASS.
- `python -u scripts/run_h26_service_parameter_collection.py --stage smoke
  --all --max-parallel 2`:1/1PASS,18.2186wallseconds,all engineering checks PASS.
  Separately reconstructed600timestamps/291yellowspans,all0.5s steps/3s yellow.
- Latest shared-account remaining21%short/70%weekly;reset epochs
  1791115053/1791598087. This is not exact task cost;no credits bought/redeemed.
  Proceeding only with the already registered bounded neutral data collection.

## H26 completion, independent validation and bounded negative decision

- Collection command above completed4/4,FAILED0;wall82.476/82.517/81.298/79.881s.
  Real WSL snapshot showed onecontroller/twochildren;WSL17889MiBavailable,swap0.
  Max_parallel2 throughout. No conflicting task or newarchitecture launched.
- `python scripts/analyze_h26_service_parameters.py --stage calibrate`:coverage
  PASS;fits pooled3s headway/.5s latency and perstyle3.5/3/2.5s headway/.5s
  latency. Fit only1631/1632,save profileSHA and rawsourcehash manifest first.
- `python scripts/analyze_h26_service_parameters.py --stage validate`:fresh
 1633/1634,1890servedlaneintervals/17507queue samples,headway5584/startup6002.
  Headwayerrorgain7.5599915%,servedcounterrorgain1.6045978%<frozen5%;perseed
 1.1680357%/2.0618496%. Queuederror0.5754460->0.5750619. No controlbenefit.
- `python scripts/audit_h26_service_parameters_independent.py`:798checks PASS,
  independently reproduces failedgate,allrawclassification statuses and medians.
  `python scripts/audit_h26_postrun_measurements.py`:125checks PASS;added auditor
  outside frozen dependency list,no frozen source/gate/profile change. Combined
  unittest suite22PASS. Saved all raw traces,exclusion and movement-stratumCSV.
- Allfive runs8523yellowspans3s,zero directnon-yellow transitions,collision0.
  Collectionteleports0/0/1/1;retained exclusions,below1%actualdepartures.
  Startup6012/6042calib and5979/6002holdout at.5s resolution;record explicit
  pre-command clock/transition censoring and first-latency-vs-fluid-loss caveat.
- DecisionFAIL_H26_PARAMETER_TRANSFER;no correction,controlscreen or PPOtraining
  authorized. Closedv1,retired1633/1634 fromfuturefitting;formal1701-1705unread.
  Summary/failure/nextquestion files saved. New question is phase-application
  clock and service parameter semantics,not increasing model complexity.
- Postrun WSL process query foundno run.py/H26collector/analyzer/auditor. Available
 18945MiB,swap0,GPU3016/16303MiB. Latest account shared remaining18%short/69%weekly,
  resetepochs unchanged1791115053/1791598087;not task-specific spending. No reset
  credit,duplicateautomation,newexperiment,Word or manuscript was generated.

## H27 startup/service semantics, bounded source audit before fresh measurement

- 2026-10-04 human adopts parameter-semantics-first direction. Read actual state,
  findings/log and WSL processes. No experiments active;available18877MiB,swap0,
  GPU1942/16303MiB. Account-wide remaining13%short/68%weekly;short reset11:57:33UTC.
  Defer new high-consumption implementation/simulation while below15% threshold.
- Scanned entry/config/legacy module/change list before edits. Added only source
  characterization/test/protocol/report;no production control/route/reward edits.
  Froze `experiments/h27-service-clock-identifiability/protocol_v1.md`:fresh
  smoke1640,conditionalmeasurement1641/1642,readonlyneutralacts,max2,no fit/control.
- Actual strict executor onfakeengine commands green at3.0s,oldobserver sees3.5s.
  Original prefix rollout matches C(T)=max(0,T-ell)/h and mass1 atell+h. Documented
  discrete-first-latency versusfluid-loss mismatch,not a newly validated model.
- Initial jointtest attempt3fixtureerrors(no legal secondnode movement,zero
  startup not allowed). Repairedfixtureonly,preserved actual model validators.
  Then25testsPASS. Sourceauditserialization hitNumPybool TypeError;castnativebool,
  addedserializationtest,retainedpartialartifact and wrote recovery1. Audit7PASS.
  All earlier H25/H26 frozen sources/gates remain unchanged. No new data fit.
- `python -m unittest tests.test_h27_service_clock_semantics
  tests.test_dbh_strict_signal_transition tests.test_h25_prefix_behavior_control
  tests.test_h26_service_parameter_validation`:25PASS.
  `python scripts/audit_h27_service_clock_semantics.py`:7PASS. Measurementcollector
  remains unimplemented;freshsimulationcount0. No tenpercent/control/optimum claim.
- Existing saved automation was an unrelated paused pedestrian PPO study,not
  reused or modified. Created one current-thread heartbeat`dbh`for the frozen
  H27 measurement and evidence-gated continuation,120min checks;quiet unchanged
  state,notify only milestones/failure/action. Direct app tool was unavailable;
  MCP tool successfully returnedACTIVE. No duplicate DBH automation was found.
- Finalshared quota7%short/67%weekly,not per-task cost. No new collector or
  simulator launched. YAML/sourceaudit/report/protocolexistence checks PASS.
  Deferred physical validation is explicitly pending,not marked complete.

## H27 continuation: actual command-clock collector and engineering smoke

- 2026-10-04 UTC: re-read actual state/findings/log and frozen protocol. No real
  WSL experiment process;available18906MiB,swap0,GPU2094/16303MiB. Shared short
  capacity reset to100% at turn entry;latest88%short/65%weekly,not task-specific
  cost. Existing heartbeatdbh retained;no new automation or credits consumed.
- Implemented isolated World.step_sim measurement wrapper and H26 immutable
  neutral engineering-harness adapter. Added all-three signal clocks,raw incoming
  vehicle positions/destinations,initial front queue and receiving observations,
  old pre-command and corrected crossing traces. No acting model/parameter edits.
- Tests first31PASS. Added independently reconstructed crossing corruption test;
  import uncovered Python3.10 starred-subscript SyntaxError. Repaired new audit
  syntax before freezing or any simulation;32testsPASS after repair.
- Frozen smoke1640/300s,then only conditional measurement1641/1642/1800s,max2.
  No fitting,control screen,training,old-heldout tuning or formal-test access.
- Smoke command:`python -u scripts/run_h27_service_clock_collection.py --stage
  smoke --all --max-parallel 1`. Seed1640 complete,24.887wallseconds,all execution
  and independent raw engineering gatesPASS. Separate analysis and independent
  analysis audit196227checksPASS;592greenepisodes,236frontmostfirstdischarges,
  zero six-initial-vehicle sequences. Smoke is engineering only,not identification.
- Conditional measurement command:`python -u scripts/run_h27_service_clock_collection.py
  --stage collection --all --max-parallel 2`;fresh1641/1642 only,1800s each.
  Keep registered coverage/semantics-only gate,not shorten rank or change demand.
- Collection1641/1642 completed,inparallel2,wall123.611/123.608s,FAILED0. Actual
  processes showed onecontroller/twoworkers;available17930MiB,swap0,GPU2529MiB.
  All16 actions/duration/reward/route/update/halting gatesPASS. Raw clockaudit
  5732454checksPASS,31566confirmedcrossings,4099completedyellowspans exactly3s.
- `python scripts/analyze_h27_service_clock.py --stage collection` retained8262
  greenepisodes,5985frontmost firstdischarges,322initial-prefix sixsequences.
  Homogeneous-style counts5/0/2 failcoverage;decision
  INSUFFICIENT_SERVICE_INTERCEPT_IDENTIFICATION. No fallbackfit/controlauthorized.
- `python scripts/audit_h27_service_clock_independent.py --stage collection`:
  5781039checksPASS,reconstructed clocks,queuedleader IDs,allcrossings,eligibility,
  six-rank times/headway/intercepts including100negative of966diagnostics.
- Actualtau firstmedian1.0s for eachstyle/seed,oldobserverlag.5s. Derivedreport
  `python scripts/summarize_h27_service_clock.py` saved fullreport,first-latency
  histograms,runoverview,sourcehashcheck and completionmanifest. No fitting or
  controller promotion;allH27raw/oldtrace/exclusions/logs/seedfailures retained.
- Registered separateH28protocol before newH28implementation/data:sharedfirst
  latency and1versus3follower-style headways,initial-prefix count before the next
  known10s decision. Fresh1670smoke,1671/1672calibration,1673/1674heldout,max2;
  no homogeneous-style startupestimate,no control/training. Searches of existing
  protocols/settings/state/config filenames foundno1670-1674previousexperiment.
- Latest account-wide remaining74%short/63%weekly;not localtaskcost. No reset
  credits purchased/redeemed. H28notimplemented orlaunched duringH27completion.
- Updated the existing heartbeatdbh to the exact prospectiveH28protocol with
  30min short-verification followup;same targetthread and ACTIVEstatus,no duplicate.
  FinalactualWSL processquery hasno run.py/collector/analyzer/auditor,available
 18854MiB,swap0,GPU4748/16303MiB(systemtotal,not claimed research allocation).
  YAML/report/decision/nextprotocolexistence checksPASS. Finalshared remaining
 66%short/62%weekly;reset17:11:01UTC and2026-10-10T02:08:07UTC. No newtraining,
  no Word/PDF,allstageartifacts retained,ultimatecontrolthresholdnotestablished.

## 2026-10-04 13:37 UTC - H28 Frozen Minimal Prefix-Count Implementation

- Read state/findings/log, frozen H28 and actual WSL process/resource state.
  No active batch. Account-wide remaining short64%, weekly62%; not task cost.
  WSL available18865MiB, swap0; GPU4521/16303MiB system usage.
- Implemented only shared tau plus pooled/three follower headways for shadow
  initial-prefix counts before next known decision. Original neutral N-MPC acts
  on all16 nodes; no predictor feedback, altered vehicle parameters or routes.
- New live-test fixture lacked departed/collision query mocks on first run;
  fixed before any H28 data, retained here as engineering failure. 56 tests PASS
  including32 old regressions and24 new causal/count/serialization/label tests.
- Stage commands frozen: smoke1670/300s/max1, only passed engineering authorizes
  calibration1671/72/1800s/max2, fit once + independent raw median audit, then
  profile-frozen holdout1673/74/1800s/max2 and independent heldout gate arithmetic.
  No gate/window/coefficient/seed tuning; retired data never used for H28 fit/test.
- Fresh smoke command: `python -u scripts/run_h28_prefix_count_validation.py --stage
  smoke --all --max-parallel 1`. Seed1670 completed22.093s, all execution, raw
  clock, causal prefix label/hash/arithmetic, safety and known-window gates PASS.
  No controller updates or fits. Proceed only to registered calibration1671/1672.
- Calibration command `python -u scripts/run_h28_prefix_count_validation.py --stage
  calibration --all --max-parallel 2`: both fresh1800s trajectories completed,
  wall134.129/134.128s. Engineering/raw audit PASS; causal count audit133270 PASS.
  All8326 onsets retained,2174 eligible available windows on16 nodes,availability1.
  Aggregate CSV lags while children run; per-run atomic status and actual PID were
  authoritative. No stale/duplicate workers; final CSV records both COMPLETED.
- `python scripts/analyze_h28_prefix_count.py --fit` performed one deterministic
  fit from6030 eligible first discharges and912 follower gaps (325/224/363 styles).
  Sharedtau1.0s, pooledh2.0s, styleh calm2.0/neutral2.0/aggressive1.5s. Allregistered
  coverage/positivity gates PASS. ProfileSHA256
  6ce8708bafa8a1903f3458bb24afa87499b2afa9be0d96d4c4f2c914fbf28248.
- `python scripts/audit_h28_prefix_count_independent.py --fit`:66 checks PASS,
  independently reconstructed eligible IDs/clocks/follower gaps and medians.
  No fit from H27, old heldouts or formal data. Sharedquota now48%short/59%weekly,
  not exact task cost. Only fresh profile-frozen holdout1673/1674 is next.
- Fresh holdout command `python -u scripts/run_h28_prefix_count_validation.py --stage
  holdout --all --max-parallel 2`:1673/1674 completed141.557/141.554s,FAILED0.
  Engineering/raw/causal audits PASS with unchanged profile/input/source hashes.
  `python scripts/analyze_h28_prefix_count.py --gate` failed gain>=5% and bothseed
  positive gates;coverage/availability/overprediction gates PASS. 2183windows,
  pooledMAE0.653687586, behaviorMAE0.673843335, gain-3.08339%, bothseedworse.
- `python scripts/audit_h28_prefix_count_independent.py --gate`:67checksPASS,
  recomputed count errors, availability, medians-before-heldout timing and gates.
  `python scripts/summarize_h28_prefix_count.py`:derived complete report/manifest,
  runoverview, predictionchange table, failureaudit and boundednegative stopreport.
  44changedwindows,44worse,0better;0pp overpredictionfrequency penalty doesnot
  capture magnitude. Raw11677663/causal276542 checks across allstages PASS.
- FinalWSL processquery:no H28/controller/run.py/SUMO processes,available18881MiB,
  swap0,GPU4660/16303MiB system usage. Account shared remaining42%short/58%weekly,
  reset17:11:01UTC/2026-10-10T02:08:07UTC;not task-specific fees,no credituse.
- Boundedbranchclosed;no evidence-backed nextcandidate registered. Retire1673/74,
  no formal1701-1705access, no repeatedoldruns, no modelcomplexity/training/Word.
  Updated existing heartbeatdbh with fullpreserved prompt/name/schedule/thread,
  statusPAUSED, toolconfirmed. This follows user-authorized failurestoprule,
  not a claim thatall drivingbehavior effects are absent orfinal10% wasreached.

## 2026-10-04 14:56 UTC - Human-Requested H29 Algorithm Redesign

- Read actual repository state/findings/log and real WSL state. No active batch.
  Human asked to change algorithm rather than extend the failed service branch.
  H24-H28/B24-B28 remain closed; all old outcomes and retired seeds are retained.
- Primary-source audit: ICML2022 Advanced-XLight pressure/moving-demand representation;
  TRC2024 platoon-pressure author record; Nature Communications2024 trajectory-state
  estimation (explicitly homogeneous behavior assumption); ICML2025 RobustLight is
  not selected. Publisher TRC104528 HTTP403 provides no unverifiable method details.
- B22 FRAP/MPLight compatibility record shows phase-map deferral, not control failure.
  Chose a genuinely distinct small shared movement-to-phase value architecture,
  APC-DDQN / BH-APC-DDQN, no static headway/startup fit, no PPO residual/graph/diffusion.
  Same pooled motion inputs and2222 parameters perarm, optional centered style-motion
  statistics; zero behavior columns yield identical initial Q. Original model/world/
  reward/action/OD/departure/routes/vTypes remain unmodified.
- Added pure movement layout/Q prototype and tests. Executed WSL tc_cu128 Python
  `-m unittest discover -s tests -p test_h29_movement_competition.py -v`:
  19tests PASS in2.140s. These are synthetic software fixtures, not traffic seeds,
  predicted departure labels, DoubleDQN training or control gains. The WSL launcher
  emitted its preexisting localhost-proxy warning, no test failures. No real collector
  or PFRL agent wrapper is implemented or registered yet.
- Saved design/literature/settings/architecture-acceptance and implementation notes.
  Architecture record was written after synthetic prototype tests, not represented
  as preregistered traffic evidence. No new simulation, fit, checkpoint evaluation,
  formal1701-1705 read, Word or PDF. Real phase mapping/feature attribution, common
  reward and live learner integration need audit and a separate frozen smoke protocol.
- Account-wide remaining38%short/58%weekly at entry,10%short/53%weekly latest;
  resets17:11:01UTC and2026-10-10T02:08:07UTC. Shared change is not this task's exact
  cost. No reset-credit purchase/redemption. Defer further high-consumption work.
- Real final WSL query: no experiment/controller/SUMO/unittest process,available
  18897MiB,swap0. Reactivated the same heartbeatdbh for the human-authorized new
  bounded engineering direction, full new objective/constraints retained, same
  thread/name,180min quota-aware followup; toolconfirmedACTIVE. No duplicate.
  Training remains unauthorized until separately frozen engineering/smoke gates.
  No claim of strongest baseline, dual10% success or algorithm optimality.

## 2026-10-04 17:58-18:40 UTC - H29 Runtime Integration and Audited Local Recovery

- Read state/findings/log, actual WSL ps/resources and account shared limits.
  No active experiment. Quota reset permits new bounded implementation;100%
  short/53%weekly at entry,76%short/49%weekly latest, not exact task spend.
- Registered H29B runtime-smoke protocol/settings BEFORE simulator work, new
  seed1810, both2222-param arms300s train+300s eval, max2CPUworkers, unchanged
  World/SchemeA/actions/routes/vTypes. Added causal features/PFRL wrapper,
  independent raw audit, isolated controller/claim/hash/config/log pipeline.
  33 unit testsPASS2.046s and compilationPASS before source/library hashfreeze.
- Command: python -u scripts/run_h29_movement_competition_smoke.py --prepare;
  then --all --resume --max-parallel2. Both1810 children failed after10s before
  first replay/update with current-lane/next-TLS mismatch. Logs/snapshots/rawticks
  retained; failed independent audit records no final runtime. No partial success
  relabeled COMPLETED. Real processes ended; no resource/algorithm failure claimed.
- Copied all22 original registered inputs/sources to hash-verified frozen snapshot.
  Separately registered narrow recovery1: unreliable lane/link equality -> explicit
  current-lane topology fallback, same95% gate, same seed/budget.33testsPASS1.793s.
  New unique output and registration, --all --max-parallel2, both complete~13.3s
  wall,27 updates each. Independent209 checks:2 coverage failures,78.4713%/
  81.7568% exact; jointFAIL retained. No long screening authorized. Frozen recovery
  source/input snapshot24 hashes preserved before further edits.
- Registered read-only attribution-semantic hypothesis; net XML/current reports
  audit4115+3537 same-edge/native-pair disagreement snapshots,0 errors, mass1.
  Official SUMO docs/source support upcoming TLS semantics; not proof of exact
  installed C++ behavior or future executed turn. No route or future-demand
  inputs supplied to agent. Logged API-assumption failure honestly.
- Separately registered H29C intended-first-TLS representation and fresh1811.
  Same architecture/features/optimizer/budget, firstTLS only, same incoming edge,
  physical kinematics kept; old physical-lane gate remainsFAILED.34testsPASS2.402s.
  --all --max-parallel2, both complete~15.316s. Independent209checks allPASS,
  intent/known-label availability100%,16nodes/4phases,27 true updates/480
  transitions per arm, evaluation0updates, initial tensor/raw/Q equality, BH-only
  style-column updates, all route/type/phase/safety/halting mismatch counters0.
- No short performance metric rankings or10% claims. Shared capacity not tasked
  spending; no creditpurchase/reset. No old retired or formal1701-1705 use.
- Source review found native trainer averages20 tickrewards vs H29 endpoint.
  New registered H29D preflight before new harness/simulation:5native-baseline
  arms, fresh1812, preserve PPO1024 rollout/settings, matched temporal reward,
  physicalqueue/dimensionlessdelay, sourcefixtures+hashes required before launch.
  Added tested intervalmean helper;38combinedtestsPASS2.270s. No H29D live run yet.
- State/findings/summary updated; latest real ps no experiment/controller/SUMO;
  available18898MiB,swap0. GPU previous absolutequery1584/16303MiB,util0,CPUsmoke.
  Reset times short2026-10-04T22:58:59Z,weekly2026-10-10T02:08:07Z. Same heartbeat
  dbh updated and toolconfirmedACTIVE/30min on the original thread/name; no
  duplicate automation. Updated prompt preserves failures, native20tick reward
  parity requirement, H29D execution gates and final independent acceptance.

## 2026-10-04 19:15-19:35 UTC - H29D Five-Arm Temporal Baseline Preflight

-Read real state/findings/log and WSL ps/resources, no active batch. Available
 18923MiB,swap0,GPU1584/16303MiB util0. Sharedquota68%short/48%weekly entry,
 56%/46%latest, not task spend; reset22:58:59UTC/Oct10 02:08:07UTC, no redemption.
-Implemented isolated native PPO/MaxPressure/neutral N-MPC wrappers and common
 per-tick Scheme A/20tick-mean harness. Original source/model/route/vTypes unchanged.
 Actual PPO referencelearning_start0; first action sampled,1024 rollout unchanged.
-First unit invocation without SUMO_HOME failed3/42 source imports, no simulation.
 Explicit existing SUMO_HOME correction made4 native testsPASS8.167s, then full
 prepared software suite42PASS4.687s. Frozen fulltestlog retained. Native PPO
 1024synthetic samples exercise GAE and64actualactor/critic steps, not traffic.
-Before traffic: python -u scripts/run_h29_matched_harness.py --prepare. Five unique
 configs/outputs/logs and source/library hashes frozen19:29:57.235577UTC; no route/
 vehicle speed mutation in new adapters/harness. Fresh1812 only, maximum2workers.
-Executed --all --resume --max-parallel2. AllfiveCOMPLETED,FAILED0; wall23.6285/
 11.8101/11.9938/16.3921/16.5740s. Learned300train+300test,stateless300test.
 Q480transitions/27updates each, PPO30samples/node and0updates expected,eval0.
-Independent scripts/audit_h29_matched_harness.py:416checksPASS; rawreward/mean
 errors0,physicalqueue/dimensionlessdelay error<=2.78e-16,route/type/action/safety/
 phaseerror0,initialQidentical,currentintent/syntheticlabels100%. No metric rankings.
-Next H29E prospectively frozen before implementation/newdata: protocol and
 settings for matched50x1800s, train1821-23,endpointtest1921-23,15runs,2workers.
 Fixed2%external and1%matchedincrement gates,pairedseed/safety/TT/throughput
 safeguards; fresh confirmation/formal remain unread/unauthorized. No200ep yet.

## 2026-10-04 19:35-20:05 UTC - H29E Implementation, Freeze and Launch

-Implemented separate bounded-screen runner/runtime recorder/streaming independent
 auditor and paired analysis. Native PPO remember interception records the actual
 unchanged buffer target; PFRL records actual replay rewards. Two predeclared train/
 eval commands use separately frozen seed XMLs, not edited route/departure inputs.
-New7testsPASS7.383s; compilationPASS. --prepare ran all49H29testsPASS7.042s,
 stored fullsoftware_test.log, verified H29D engineering prerequisite, generated15
 uniqueconfigs/status/output/logs, froze112source/input and2library hashes at
 19:58:58.819506UTC. PENDING15 before launch, real WSL no experiment process.
-Sharedcapacity45%short/44%weekly at19:58:55UTC; resetting22:58:59UTC/Oct10
 02:08:07UTC. Account-wide changes are not exact research task cost. No purchase
 or reset redemption. No retired/formal data used; no old batch rerun.
-PASS pre-run check recorded before traffic. Started hidden Windows wsl.exe helper
 PID80168 with --all --resume --max-parallel2 at20:01:26.067057UTC. Real unique
 WSLcontroller350,children434PPO/433APC. Snapshot4th episode in progress;0complete
 runs,2RUNNING,13PENDING,0FAILED. Actual child PIDs/status match, logerrors0.
-First3completed training episodes: PPOteleports131,APC0,bothcollisions0. Retain
 all safety failures and full seeds under frozen qualification rule; do not tune
 SUMO inputs or gate, do not infer comparative endpoint benefits. Original PPO
1024rollout not yet full at that snapshot; Q real updates observed.
-Resources available17447MiB,swap0,GPU1902/16303MiB,util0. Approx1min/episode
 earlytime implies roughly3-6hbatch plus audit, subject to traffic/optimization
 changes. Existingdbh heartbeat update confirmedACTIVE/120min, original name/
 thread preserved; no duplicate. While controller/child/auditor/analyzer alive,
 only light monitoring. Fully completed batch automatically audits/analyzes;
 independently review before any separately registered fresh confirmation.
-No final control evidence/dual10%/global optimality, noWord/PDF, no200ep launch.
-20:08monitor: PPOepisode7/50(first1024native rollout updated16nodes), APC8/50
 and1288optimizersteps. Completed6/7episodes retain224/10teleports,collisions0,
 route/typeerrors0. This safety evidence must affect unchanged method gate;
 do not erase it or promote based on later metrics. No endpoint test yet.
-Read-only post-launch check: all112registeredsource/input and2library hashes
 stillmatch; stateYAML parses. Same heartbeat readback ACTIVE/120minutes confirms
 originalthread/name retained. Latest account remaining38%short/43%weekly at
20:08:05UTC, not exacttaskcost. Healthy localjobs continue unchanged.

## 2026-10-04 22:04-22:09 UTC - H29E Light Monitoring Only

-Read state/findings/log, actual WSLps, all15status records and only recent160
 lines for active logs. Controller350 unique and alive; initial workers advanced
 naturally through queue without repeated launch. Final snapshot9COMPLETED,
2RUNNING,4PENDING,0FAILED;BH1822/test1922 PID538episode40, PPO1823/test1923
 PID616episode2. Both childcmdlines/PPID350 match status, no stale RUNNING.
-Read completed execution/runtime metadata only for budgets/evalfreeze/boundaries/
 safety and elapsed time, not interim performance ranking. Learned jobs have51
 episodes logged,stateless1; reviewed eval has0updates and unchanged weight hash.
 Completed/active logs have0traceback/Killed/TypeError/CUDA-OOM/explicitphase/
 shape/action/reward/behaviorerror hits. No rerun/newtraining/audit process started.
-Raw endpoint teleport metadata1921:PPO157/APC3/BH10/MP4/N-MPC0;
1922:PPO168/APC3/MP0/N-MPC0. Whole-run counts retained in monitor table;all9
 completed collisioncounts0. This safety evidence is not a resource or codecrash;
 eligibility cannot be rescued by metric gains or weaker rules. Allseed records
 retained; full independent streaming safety/metric/reward audit remains pending.
-Readonly registered hashes112source/config/input+2library allmatch22:07UTC.
 No independent_audit.json or screen_decision.json yet, consistent with livebatch.
 No frozen code/config/protocol/library/source edited. FullOD/depart/route/vTypes/
 reward/action16-node signal boundaries remain frozen; no retired/formal data read.
-WSL available18210/19669MiB,swap0/5120,GPU1589/16303MiB atsample(util0),
 Ediskfree102714966016bytes. Learnedwall2470.100-2830.375s,stateless45.995-64.466s;
 rawbatchremaining roughly80-110min fromsnapshot, independentaudit notincluded.
 Maintain existingdbh120min checks and2workers; no duplicate automation orworker.
-Sharedaccountremaining33%short/42%weekly at22:04:59UTC;reset22:58:59UTC and
 Oct10 02:08:08UTC. Change since prior38/43 is accountshared,not taskexpense;
 no purchase/resetredemption. Only monitoring/statefiles updated this heartbeat.
 NoWord/PDF, no confirmation/formal authorization, no10% or optimalityclaim.

## 2026-10-05 00:22UTC - H29E Failure and Serial Read-Only Audit

-Read research-state/findings/log from actualLibSignal repository; inspect
 realWSL processes,15status files/controller/hoststdout and failedBH log.
 ControllerSTOPPED_AFTER_FAILURE23:23:11.810091UTC:14complete,onefailed,
 no running/pending. No actual experiment/controller/audit process atentry.
-Failedh29e_bh_apc_ddqn_train1823_test1923:exit1,wall1732.463657136s,
 PermissionError[Errno13] at temporary.replace(status.json). Last print
 episode37/decision180/6657updates; exact partial coverage awaits raw audit.
 Preserve failed status, gzip records, summaries, claim and all source files.
 No proof of OOM/numeric failure or of a particular external file-lock owner.
-Freezeexperiments/h29-movement-competitive-ddqn/protocol_failure_review_v1.md:
 read-only accounting, no changed safety gates, no seed removal or newtraffic.
 Eight testsPASS using python -m unittest tests.test_h29_failure_review -v.
 Original auditor keeps its full-batch engineeringFAIL; verify14complete
 records and independently rebuild failed partial without creating fake runtime.
-Start hiddenWSLhelper17868 at00:22:29UTC:
 /home/lee/anaconda3/envs/tc_cu128/bin/python -u scripts/audit_h29_failure_review_v1.py --run
 WSLreviewPID320 observed00:22:33UTC. Exclusive review lock/newoutput,
 protected metadata fingerprints and source/test/protocol hashes frozen before
 serial original audit thenpartialreview. No duplicate analyzer or training.
-Reviewoutputs:outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/failure_review_v1/.
 On independently confirmed necessary safety failure, stop registeredcandidate,
 report engineeringincomplete and methodfailure separately, no wasteful retry
 merely to complete an alreadydisqualified arm. No confirmation/formal stage.
-Sharedquota88%short/39%weekly at00:21:42UTC; resetsOct5 05:04:33UTC and
 Oct10 02:08:07UTC. Previous99/41at00:06 is accountwide,not precise taskcost.
 WSL18908MiBavailable/19669,swap0/5120,GPU1584/16303. Local audit may continue
 safely; maintain one existingdbh monitor at30min while readonly reconstruction.
 No newlyread retired/confirmation/formal data, no reward/action/route edits,
 no10%claim or globaloptimality, no Word/PDF.

## 2026-10-05 00:55UTC - Healthy Read-Only Audit Monitoring Only

-Read state/findings/log; actualWSLps confirms unique review320 and child
 originalauditor422,33m13s/33m06s elapsed,CPU22%/RSS350536KiB for auditor.
 No experimental controller/run.py/SUMO or duplicate auditor. Original task
 statuses freshly read:14COMPLETED,1FAILED,0RUNNING,0PENDING; no relabeling.
-/proc/422/fd/3 points to h29e_ppo_train1822_test1922/ticks.jsonl.gz;
 /proc/422/fdinfo/3 compressed position1897361408bytes. This is physical
 streaming progress, not a claim that preceding records passed final audit.
 original_audit_stdout/stderr empty; hoststdout retains starting message;
 hoststderr contains only pre-existing WSL localhost-proxy warning.
-No completed original/partial audit or decision yet. While actualauditor
 remains alive, do not launch another, change frozen review sources or start
 recovery/confirmation/formal. Only state/findings/log/monitor updated.
-WSL18673/19669MiBavailable,swap0/5120,GPU1589/16303MiB(util0%). Shared
 short83%/weekly39% at00:55:32UTC;naturalresets05:04:33UTC andOct10
02:08:07UTC unchanged. Changes are accountwide,not task cost;no redemption.
 Healthy large raw-record audit warrants retaining the same30min heartbeat,
 not empty polling or a duplicate automation. No new traffic/training, no
 forbidden seed reads, no result fabrication or Word/PDF.

## 2026-10-05 01:25UTC - Read-Only Audit Advances to Seed1823

-Read actualrepo state/findings/log and accountquota; realWSLps confirms
 reviewer320 and originalauditor422 remain unique,63m09s/63m02s elapsed.
 AuditorCPU20.9%,RSS347136KiB;no controller/run.py/SUMO or duplicate audit.
-/proc/422/fd/3 now points to APC train1823/test1923/ticks.jsonl.gz;
 fdinfo compressedposition94273536bytes. Do not interpret file progression
 as independentPASS before artifact completion. Originalstdout/stderr remain
0bytes; hoststdout unchanged, hoststderr only known WSL proxy warning.
-All15originalstatus files reread:14COMPLETED/1FAILED/0RUNNING/0PENDING.
 No original/partial final audit or reviewdecision yet. No new training,
 recovery, repeated auditor, source/config/gate changes or formaldata reads.
-WSLavailable18694/19669MiB,swap0/5120,GPU1589/16303MiB(util0%). Shared
 quota81%short/38%weekly at01:25:39UTC;naturalreset05:04:33UTC andOct10
02:08:07UTC,not taskexpense. No purchase/redemption. Keep existingdbh30min
 follow-up for this advancing, resource-healthy audit; no extra automation.
 Updated only state/findings/log/monitor; no metric or safety conclusion yet.

## 2026-10-05 01:55-02:04UTC - Independent Closure and Automation Pause

-Read state/findings/log,actualprocesses/resources/sharedquota. No actual
 experiment/review/auditor alive at01:55; newartifactcompletion01:41:58,
 reviewwall4760.106263393s. Read originalchecks/counts,partialall51checks,
 rawcoverage,lastpartialepisode,15seedrows andallreports beforedecision.
-Originalaudit1255checks/1251PASS/four expectedincomplete failures only:
 failedBHstatus/runtime,paired_initial_Q1823missingfromoriginalcompleted-only
 lookup,andall15complete. PreservefullbatchengineeringFAIL,notoverridePASS.
 Partialsource confirmsinitialQ/stateequal againstAPC;pairedFAILisnotmismatch.
-FailedBHraw37full1800sepisodes andone10sdecision inepisode38,133220ticks,
6661decisions/6658updates,37saved summaries/122teleports/0collisions. Nofinal
 test1923/runtime/replaycheckpoint;allfailurelogsandseedsretained unchanged.
-Addseparate scripts/verify_h29_failure_review_outputs_v1.py and6fixtures.
 Command:python -m unittest tests.test_h29_failure_review tests.test_h29_closure_verification -v
 Result14testsPASS. Command:python -u scripts/verify_h29_failure_review_outputs_v1.py
 Result7461independentchecksPASS/0FAIL in8.498904363s,closureartifact02:01:57UTC.
 Independentlyrebuild CSVmeans/sampleSD,pairrates/three-seedmeans/missingpairs,
 source/inputhashes,episodefile-vs-runtimeandsafety totals; recountfailed
 compresseddecisions/hash/updates. Do not repeatlarge rawtickaudit: original
 preservedindependentstreamingpasses1623620ticks,secondaryscopeexplicit.
-Original112source/config/input+2library hashes andfrozenreview3hashes match;
 protectedmetadata/rawsizes/mtime unchanged. Noalgorithm/route/reward/action,
 seed/config/protocolgate changed. No newtraffic/controller/learner launched.
-All15slots/240directedseed-metricpairs/80comparison-metricmean slots retained.
 BHobservedn2/planned3,thirdMISSING;noneofits three-seedpairedmeansfilled.
 OnlyneutralN-MPC meetsallthreeexternal safetyqualifications inthisscreen.
 APCteleports121/118/109,BH218/100pluspartial122; zerocollisions/phase/route/
 typeerrors do not removeteleportdisqualification. Unsafearmsnotseedfiltered.
-APC vsneutralN-MPCpairedqueue+11.889489% +/-3.654386pp,delay-10.662194% +/-
4.230918pp,TT+1.522127%,throughput+0.467418%. Notdual10% orformalbenefit.
 BHvsAPC1921/1922queue-10.505935%/-0.104149%,delay-1.464267%/+5.723807%,
 missing1923. Queuepositive0/2,max1/3withremainingseedcannotpassfrozen2/3;
 no additional endpoint needed to establish that necessaryconditionfailure.
-CloseboundedH29E withINCOMPLETE_ENGINEERING_AND_FAILED_NECESSARY_SAFETY_GATE,
 preserveengineerfilesystemfailure separatelyfrommethodsafetyfailure. No
 evidencednewboundedhypothesis exists; appautomation_update iddbh returned
 statusPAUSED, samekind/name/thread/30minschedule/goalandconstraintsretained.
 No duplicateautomation, no confirmation/formal/200ep authorization orblindscan.
-ResourceWSLavailable18903/19669MiB,swap0/5120,GPU1584/16303MiB. Sharedquota
75%short/37%weekly at02:03:48UTC;resets05:04:33UTC/Oct10 02:08:07UTC. Changes
 accountsharednotprecise taskcost;no purchase/redemption. No retired/formal/
 reservedconfirmation data read, no Word/PDF/fakedvalues oroptimality claim.

## 2026-10-06 Hong Kong - H30 Redesign and Source-Only Prototype

-Human again requests algorithm redesign after bounded H29 closure. Read real
 researchstate/findings/log; actualWSL coldstart shows no experiment/controller.
 Accountshared capacity99%short/36%weekly,WSL18863/19669MiBavailable,swap0,
 GPU1616/16303MiB. Initial nvidia-smi PATH missing; explicit WSLbinary works.
 Repository has no Gitmetadata; pre-data protocol and actual hashes provide
 registration proof, not a fabricated commit. No existing files deleted.
-Read primary SPIBB ICML2019, factoredmultiagent SPI ICML2024, Advanced-MP
 ICML2022, authorTRC2024platoonpressure abstract andcapacityaware TCNS source.
 Their mechanisms motivate referenceabstention, jointnetworkchecks andcommon
 movingdemand; no theorem, prestige orpublishedgain transferred to local result.
-Beforeimplementation create H30design/architectureprotocol/settings andbounded
 validationplan. Add reference_pareto_dynamics.py,44fixtures andsource-only
 check_h30_architecture.py. Architecture tests start only after actual16file
 registration01:21:43.641833UTC. DecisionSOFTWARE_ONLY_PASS01:21:44.567470UTC,
44PASS0.046s,preparation5.433730295s. No simulator or learned policy launched.
-Run selected H29architecture/failure/closure andH30fixtures:77PASS1.843s.
 A readonly posthash helper first fails becausehashlib.file_digest is unavailable
 inPython3.10; compatibleSHA256 helper then verifies112protectedfiles,2libs,
16H30registeredfiles unchanged. Existing original registration/source preserved.
-Nestedcommon39coef areidentical;optional18coef fitresidualonly. Missinglabels
 exactneutralfallback;57nominalslots noteffectivecapacityparity. Registerplacebo
 permutationcontrol. Predictionbounds empirical,notphysical safetycertificate.
-Pre-data review identifies multiaction extrapolation gap in single-node plan.
 Preservev1/hash;writevalidation_plan_v2 beforeanytraffic,add1/2/4/8/16node
 jointbranches/supportconstraints. Exactlegacyqueue/speedloss/rewardclarification
 lives in newh30a_architecture_report.md; no actualH30 metric hasbeenextracted.
-Record prototype scope andnextcausalcollector/replay audit inresearchstate.
 Fresh30100smoke requires itsownconcreteconfiguration/source/RNG/cache/native
 clockregistration beforetraffic. Training/holdout/actionscreen/formal remain
 gated andunread;notindependent10percentsuccess,newPPOoroptimalityclaim.
-Resumeexistingdbhviaappautomation_update afternewhumanredesignauthorization,
 samekind/name/thread/30minschedule;returnedACTIVE. Newprompt replacesold
 readonlyH29reviewwithboundedH30causalreplay/modelvalidationwork,retainsold
 closures/protectedseeds/fixedenvironment/quota/safety/stoprules. It doesnot
 authorizeunregisteredtrafficorlongtraining. Accountsharedremaining88%short/
34%weekly at01:27:27UTC;notthis task'sprecisecost,nopurchaseorredemption.

## 2026-10-06 01:57-02:10UTC - H30B Engineering Registration and Launch

-Read state/findings/log,real WSL processes/resources andshared usage. No active
 old research process. Shared81%short/33%weekly remaining,WSL18907MiBavailable,
 swap0,GPU1490/16303MiB. No credit redemption/purchase or quota-as-task-cost claim.
-Read source entry/config/native neutral comparator/cache writes and official
 https://sumo.dlr.de/docs/Simulation/SaveAndLoad.html. It explicitly warns of
 RNG opt-in and unsaved internal model state. No save/load exactness assumed.
-Before traffic write protocol_identity_replay_v1.md andactual settings; implement
 current-only12+6features, engine/Python cache/RNG bridge, new standalone runner
 andindependent raw arithmetic/identity auditor. Original agent/world/trainer,
 reward/route/vTypes/phase unchanged. Current acceleration/gap recorded equally
 butnot added to frozen12featurecols;unknownstyles/intents retainexactfallback.
-33initial feature/cachefixturesPASS0.026s;5independent auditorfixtures added;
 combined44prior+38new=82PASS0.061s. Only software,no inference of efficacy.
-Command:python -u scripts/run_h30_identity_replay.py --prepare
 Resultregistered2026-10-06T02:09:56.564023UTC,31actualsource/input hashes,
 WSL-localruntime/immutable routeandnet copy checks plusnative libraryhashes.
 Protocol binds H30v1+v2 andmetricclarification. Originals remainhash-identical.
-Command:python -u scripts/run_h30_identity_replay.py --run
 ActualWSLcontroller425/child426 observed alive19s/18s. Source300s=600ticks
 FIRST uninterrupted;two10sreferenceonly replays each30snapshots afterward,
 max1800ticks,one worker,900s wall timeout. No intervention/predictive fit or
 newPPO/DDQN/closedbatch rerun. Uniqueclaim/mutex andhashverified output sync.
-Independent final gate remains pending. Do not repeatcontroller/child/auditor,
 change frozen files, assume save/load completeness or silently useunpaireddata.

## 2026-10-06 02:10-02:18 UTC - H30B Failure, Read-Only Closure and Pause

- The fresh seed 30100 child stopped at 02:10:54.883628 UTC after
  50.108636716 seconds with the registered necessary safety failure. The
  source was collected first and completed all 600 ticks without recorded
  collision/teleport/route/type violations; branches executed only 72 and 60
  ticks. Keep 732 / 1800 actual ticks, 36 / 90 completed intervals and all
  original snapshots, partial rows, traceback and missing raw_result.json.
- replay_a window 3, tick 11 / time 36.0 seconds reported colliding vehicle
  IDs 2.0 and 2.2 plus teleport-start ID 2.2. Do not interpret ID cardinality
  as number of crashes. No predictive intervention or learned policy was used.
- Original independent audit finished 02:11:23.525603 UTC and remains
  ENGINEERING_INCOMPLETE, 18022 PASS / 598 FAIL. Failure categories are 538
  replay components, 54 incomplete intervals and six individual raw/status/
  query/tick/log/safety checks. No unexpected hash, clock, metric arithmetic
  or route/type failure was found. Maximum metric error 8.326672684688674e-17;
  feature error 3.3306690738754696e-16. A successful wrapper exit is not PASS.
- Freeze separate protocol_failure_closure_v1.md, new read-only verifier and
  seven software fixtures; no edits to original frozen H30B scripts or inputs.
  Executed: /home/lee/anaconda3/envs/tc_cu128/bin/python -u
  scripts/verify_h30_identity_failure_v1.py from the actual WSL research repo.
  It registered its three new files and original audit digest before work.
- Read-only verification finished 02:17:42.915363 UTC in 13.741449614 seconds:
  seven fixtures PASS; 3247 independently rebuilt checks PASS / zero FAIL.
  It streamed existing raw ticks, reconstructed node-sum stopped queue,
  dimensionless speed loss, native pointwise / 20-tick SchemeA rewards,
  clocks, cache digests, route/type guards, all 538 original mismatches and
  exact original PASS/FAIL counts. 31 original inputs, three native libraries,
  protected prior hashes, 75 output-sync digests and original audit preserved.
- First acceleration/speed divergence already occurs at window 0 / tick 1.
  Exact engine identity is not established even with XML RNG state present;
  the particular SUMO internal subsystem responsible remains UNKNOWN.
  Decision VERIFIED_NEGATIVE_ENGINEERING_CLOSURE means the failure evidence
  is verified, not that engineering, behavior prediction or control passed.
- Pause same existing automation dbh through automation_update, preserving its
  name, kind, thread and 30-minute schedule; add a closure override to retained
  historical goal/constraints. Tool returned PAUSED; saved TOML checked at
  02:17:54 UTC confirms PAUSED. No duplicate automation or H30C launch.
- Real process query after verification found no research controller/child/
  auditor/analyzer/run.py/SUMO. WSL available 18910 / 19669 MiB, swap 0 / 5120,
  GPU 1508 / 16303 MiB, utilization 0%. Account-wide remaining 62% short /
  30% weekly, resets epochs 1791266864 / 1791598087. No credit redemption,
  purchase or attribution of account-wide usage to exact task cost.
- Update current state and findings; write h30b_closure_report.md with original
  failure and secondary verification links. Close registered collection route,
  not infer a completed H30 efficacy failure. Training / heldout / action /
  closed-loop / confirmation / formal remain unrun and unauthorized. No
  unpaired replacement, retry, weaker safety rule, old batch or blind sweep.
  Retired / reserved data remains unread. Dual 10% and global optimality are
  unestablished. No Word/PDF or invented metrics.

## 2026-10-06 - H31 Algorithm Redesign and Software-Only Review

- Human latest request: redesign algorithm after H30B engineering closure.
  Read state/findings/log, actual configs/source, autoresearch/brainstorming skills,
  real WSL resources/processes and account-wide usage. No historical inference of
  running jobs, old traffic rerun or reserved-data read. Pre-edit repository and
  entry/config/changed-versus-unchanged/risk overview provided to human.
- Consult primary ICML2022 CVPO and ICML2017 CPO papers. Newer RobustLight2025,
  L4DC2025 and2025transport papers scoped in literature audit; abstract-only access
  is explicitly limited, not full-text validation. Pick one bounded small
  constrained-learning candidate rather than sweep architectures/complexity.
- Freeze design/protocol/settings/validation plan before fixture execution.
  Add432-parameter shared-phase actor/independentcritic, finite discrete E-step,
  complete model+optimizer actor rollback and37 source-only tests. No live
  mapper/teacher imitation/return fitting/traffic controller or efficacy implied.
- Command: python -u scripts/check_h31_architecture.py --prepare
  registered05:03:29.098425UTC, finished05:03:33.689094UTC;37testsPASS,
  wall13.385966414s incl imports;164protected checks PASS, source/libs unchanged.
  Outputs architecture_v1. No package installation, simulator or traffic update.
- Register then execute python -u scripts/audit_h31_architecture.py.
  Original independent review finished05:06:51.903680UTC;231PASS/1FAIL.
  Failed target_exists:1, numeric-seed31001 fixture1. Independent SLSQP feasible.
  Production abstained after premature L-BFGS-B convergence. Preserve all arrays,
  failed check, source and registration; not an efficacy failure or relaxed gate.
- Read-only diagnosis on the SAME preserved example finds inactive-KL optimum:
  reward0.6990076305944166, KL0.01828867936260578, both costs at original bounds.
  Native entropy-dual eta~5.85e-5, cost2excess~0.0002883, gap~0.0030994. No traffic
  data, new numeric seed or coefficient/gate tuning. Independent LP provides a
  primal/dual certificate, not a traffic oracle.
- Add separate recovery1 wrapper/protocol/tests/settings/reviewer (frozen original
  files unedited). Command: python -u scripts/check_h31_architecture.py --prepare
  --settings experiments/h31-reference-constrained-variational/settings_numerical_recovery1.json
  registered05:12:54.584060UTC, finished05:12:59.090809UTC;46/47testsPASS,
  one new weighted duplicate-row target unavailable because LP extremes failKL.
  Correct abstention; original47-test log/FAIL preserved. No whole-batch retry.
- Command: python -u scripts/audit_h31_numerical_recovery1.py
  finished05:13:46.432795UTC;284PASS/2FAIL, the latter accounting/software flags.
  All original eight numeric examples and independent objectives pass. Retain
  this negative review; no false PASS or hidden missing target.
- Register second/final local software repair: EXACT duplicate estimated rows
  tied before solve, weights summed and original-row certificate rebuilt.
  Jensen proof in protocol; no approximate pooling, tolerance relaxation,
  extra multi-start or different seeds. Native source/432model unchanged.
- Command: python -u scripts/check_h31_architecture.py --prepare
  --settings experiments/h31-reference-constrained-variational/settings_numerical_recovery2.json
  registered05:16:13.357174UTC, finished05:16:19.611932UTC;50/50PASS,
  wall19.452957454s,216protectedhash checks. All prior assertions unchanged,
  original37 regressions plus10repair assertions plus3exacttie assertions.
- Command: python -u scripts/audit_h31_numerical_recovery2.py
  finished05:16:32.063203UTC, wall3.301094540s;345PASS/0FAIL, independently derived
  active-set LP dual upper bound, original8examples, weighted expansions,
  originalnegative logs/hashes preserved. SciPy SLSQP intermediate bounds-clipping
  warnings retained; converged feasible endpoints verified, no warning suppression.
- Real05:16:48UTC WSL query: no run.py/SUMO/h29/h30/h31 research processes.
  Memory18899/19669MiB available,swap0/5120;GPU1602/16303MiB util2%.
  Latest sharedremaining39%short/26%weekly (initial55/29, intermediate49/28).
  These are account-wide, not exact task costs. Resetepochs1791266864/1791598087;
  no purchase/resetcreditredemption. Units/OD/depart/route/vTypes/reward/phase fixed.
- Update SAME app automation dbh under the human new-design resumption, preserving
  name/kind/thread/30min schedule. Tool returned ACTIVE. Prompt replaces H30 work
  with H31B causal/return/imitation/native-reward integration and requires concrete
  pre-simulation registration; not direct long training or use of reserved seeds.
- Currentdecision SOURCE_ONLY_PASS_NOT_EFFICACY. Update state/findings/report.
  Queue/delay final10%, behavior increment, teacher imitation safety and all16
  physical safety are UNKNOWN/unestablished. No Word/PDF generated.
- Saved automation.toml independently confirms SAMEdbh ACTIVE, heartbeat kind,
  unchanged name/thread and30min schedule. Final source/library hashes and345/0
  review counts independently recounted. State and ARA YAML parse, unique node/
  session IDs checked; epilogue records user-authorized pivot, AI-selected
  hypothesis, three software experiment stages and two scoped claims, not live
  traffic success or a user-endorsed optimal algorithm.

## 2026-10-06 heartbeat: H31B1 current-feature reference probe

- First read state/findings/log and actual WSL/query shared limits. No research
  process active. WSL18842/19669MiB available,swap0,GPU1616/16303MiB. Shared
  remaining29%short/25%weekly. Read native source/config/static vTypes only;
  no retired data/confirmation/formal seed read. Old H24-H30/B24-B28 stay closed.
- Freeze experiments/h31-reference-constrained-variational/
  protocol_current_feature_probe_v1.md and settings. Implement current movement
  assignment/native phase mapping,10 physical+3 optional type-share features,
  22 tests including independent arithmetic. Missing labels exact0, not grid
  proportions. Current firstTLS intent is not realized future turn. Input vType
  speedFactor1.08 flagged signed-delay risk BEFORE probing; not silent clipping.
- Command: Ubuntu-20.04 /home/lee/anaconda3/envs/tc_cu128/bin/python -u
  scripts/run_h31_current_feature_probe.py --prepare; registered
  06:01:01.961637UTC,108 source/input hashes,248 protected checks,72/72PASS.
- Command: same interpreter scripts/run_h31_current_feature_probe.py --run;
  one worker,fresh31100/300s,900s cap. Child finished06:02:17.101442UTC;
  audit06:02:27.337595UTC; controller06:02:28.288513UTC COMPLETED. Exclusive
  WSL-local lock/status/claim with no duplicate, all runtime receipts SHA synced.
  Native agent/world/trainer/routes/reward/action unchanged; no learner or BC.
- Raw independent audit174216/0,600ticks,30intervals,16nodes/4actions; current
  intent9143/9143mass. Errors feature5.951230019896059e-08,metric/reward
  5.551115123125783e-17;zero collision/teleport/route/type/phase violations.
  Two initial/final model hashes equal,updates0. Preserve completed/unfinished
  trip bookkeeping; short reference probe is not a controller efficacy test.
- Independently recount174216checks and348 frozen digests unchanged after
  execution. Do not rerun old audit batches. Probe measured590 negative native
  tick-node delays; no result fabricated/clipped. Signed cost interface is a
  REQUIRED model-domain correction before fitting, not a reward change.
- Fresh real process query empty; available18896/19669MiB,swap0,GPU1636/16303.
  Shared quota reached15/23then naturally reset97/22 at06:08:16UTC; not exact
  task cost,no credit redeemed. Register H31B2 signed-return SOFTWARE ONLY,
  31002fixtures; no new simulation or teacher/heldout authorization.

## 2026-10-06 H31B2: exact signed-cost software interface and local repairs

- Register protocol_signed_returns_v1/settings; no traffic. Model same432,
  queue softplus,reward/delay linear; equal finite-batch cost/bound translation,
  expected-next-policy native signals,fullmodel/nonemptyoptimizer rollback and
  unvalidated-estimate abstention. Old source,metrics/reward/gates not changed.
- Command python -u scripts/check_h31_architecture.py --prepare --settings
  experiments/h31-reference-constrained-variational/settings_signed_returns_v1.json;
  registered06:15:17.293051UTC,finished06:15:37.613151UTC,30fixtures27PASS/3ERROR,
  wall56.142781003s,364protected checks. Three double-vs-float isclose failures
  occur before any optimizer step; new source error, not method/traffic failure.
- Separate protocol_signed_returns_recovery1/new corrected helper/settings/
  inheritedSAME30test entry. Exact scalar dtype fix only, no original edit.
  Same command with settings_signed_returns_recovery1.json registered
  06:17:57.906065UTC; subprocess MKL/libgomp import error,NO fixtures executed.
  Failed decision/log/source all preserved; wall26.50482645s,399protected checks.
- Final local import-order registration protocol_signed_returns_import_recovery2,
  numpy-first new entry; SAME source helper,assertions,31002fixtures and gates.
  Same command settings_signed_returns_import_recovery2.json registered
  06:19:18.441016UTC;finished06:19:25.255482UTC,30/30PASS,440protectedchecks,
  wall24.20253905s. No MKLforce,dependencyinstallation or numerical multistart.
- Command python -u scripts/audit_h31_signed_returns_import_recovery2.py;
  independent signed primal8cases/native targets/fullmodel+nonemptyAdamrollback
  170PASS/0FAIL,original72regressionsPASS;finished06:19:49.276915UTC,
  wall5.557522842s. Original failures and590signed probe labels preserved.
  Intermediate SciPy bound warnings retained, final certificates reconstructed.
- Shared remaining88%short/21%weekly at last limits read after natural reset;
  not task cost,no purchase/redemption. H31B2 SOFTWARE_ONLY_PASS, not complete
  real learner/critic support/physical safety/efficacy. Next implement/test/
  concretelyregister H31B3 fresh teacher31101/31102 before livecollection/BC.
  Student31103 and screen/confirmation/formal remain unauthorized/unread.
- Final independent lightweight recount170/0,47currentregistered source/library
  digests unchanged. Real06:24:11.789479UTC WSL research process query empty,
  available18849/19669MiB,swap0,GPU1189/16303MiB,util1%. All command sessions
  completed; no pending simulator/controller/auditor execution in this heartbeat.
- Update SAMEdbh automation ACTIVE,unchanged name/thread/30min schedule; saved
  prompt advances H31B3 concrete teacher/BC integration, prohibits repeating31100
  or treating reference/softwarePASS as complete learner/behavior efficacy.
  Deprecated app entry returned unavailable; official MCP update succeeded.
  No duplicate automation,no experiments launched by the scheduling update.

## 2026-10-06 H31B3: actual fresh teacher/warmstart preregistration

- First read state/findings/log; no real WSL research process at06:28:19UTC.
  Shared remaining83%short/20%weekly initially,74%/19%later; shared not task cost.
- New protocol_teacher_collection_v1/settings + causal collector and passive
  three-arm BC/reference-action return helper/tests/independent auditors. No
  original agent/world/trainer,metric,reward,phase,input or old frozen file edit.
- Registered06:47:32.866344UTC BEFORE fixtures/traffic:141source/input,
  487protected checks, native runtime/library hashes. Command python -u
  scripts/run_h31_teacher_collection.py --prepare;116/116PASS,3.038s fixture,
  preparation finished06:47:46.170168UTC. New14fixtures include real torch updates,
  fullmodel+both nonemptyAdam rollback, current-label permutation/missing fallback.
- Only fresh31101/31102 each1800s,3600ticks/180decisions/all16, max2/900s wall each.
  Raw/route/type/clock/reward/actual stopped queue/signed delay audit perseed.
  Both PASS permit exactly100epoch passive neutral/BH/permutation fit on5760
  NEW rows; scales/bounds computedonce from reference MC and hashed before
  optimizer creation. Final2300actor+2300critic steps eacharm, no bestepoch/sweep.
  Reference taken-action fit is NOT student/unobserved critic validation.
- Prelaunch real06:48:01.793976UTC no processes,19022/19669MiB available,
  swap0,GPU1232/16303MiB. Launch python -u scripts/run_h31_teacher_collection.py
  --run --all --resume --max-parallel 2. No student31103/screen/heldout/formal
  authorization;31100 not repeated or fitted. All failures/seeds retained.

## 2026-10-06 H31B3: executed two new references, audited safety failure, bounded stop

- Actual two children417/418 with controller336.06:48:59UTC both61/180intervals.
 31102 stops06:49:40.333931UTC at3306ticks/1653s/vehicle12.85 firstteleport;
 31101 stops06:49:43.399177UTC at3439ticks/1719.5s/vehicle4.169. Collectionwall
 57.648901590/60.713256987s. Both0collisions/route-type errors/learningupdates.
  Controller keeps each failed raw/log/seed, SHA-copies receipts and runs new
  streamingauditor once perseed, then exits1 STOPPED_AFTER_FAILURE
  06:53:32.348626UTC.2FAILED/0COMPLETED/0RUNNING/0PENDING, original statuses kept.
- Independentraw audits31102:7149964PASS/5FAIL;31101:7524779PASS/5FAIL.
  Only required incomplete/raw/tick/interval/zero-teleport failures, not a shape,
  hash/reward arithmetic error. Signednegative delays918/446 preserved; common
  nativeerror7.105427358e-15,feature<=5.95e-8,intent1.0/exclusions0. No fit launched.
- Added separate protocol_teacher_failure_review_v1 and read-only reviewscript,
  command python -u scripts/review_h31_teacher_failure.py --prepare freezes
  review source/protocol/original registration BEFORE executing small review.
  Independent tail41ticks/lastfull20interval/nativefloat32reward/queue/delay/
  phaseclock/firststoppingvehicle/actioncount/hash/failure arithmetic confirms
 1980PASS/0FAIL,487protectedchecks,finished06:56:22.989142UTC. No original large
  audit or oldH31B1/B2 audit rerun. Reference6745ticks/3372.5s actualsim budget.
- Both necessary safety failures cancel passivefit authorization by frozen gate.
  No learntactor/E-step/student31103 or reservedscreen/confirmation/formal read.
  Cause is reference necessary SAFETY failure, not proven resource/file-lock
  outage; safety exceptions preserve tracebacks. Does NOT test H31 policy gain.
- Shared remaining67%short/18%weekly; initial83/20,delta is account-wide,not exact
  taskcost. No credits purchased/redeemed. No WSL researchprocess06:54:17.825165,
 18906/19669MiB available,swap0,GPU1237/16303,util2%. Quota/resources NOT stopcause.
- Full report h31b3_teacher_negative_evidence_report.md. Close boundedreference
  direction, no evidence-supported registered safe successor, pause SAMEdbh;
  do not blindscan, weaken safety or select replacement seeds to manufacture10%.
- Final06:59:19.527075UTC real H31 process listempty;18895available/19669MiB,
  swap0,GPU1241/16303MiB. SAMEdbh update returnedPAUSED, preserved name/thread/
  30min schedule and quiet notification/goal/constraints; no duplicate. State
  pause is bounded safety closure, not a quota block or completed final algorithm.

## 2026-10-08 H32A: explicit human redesign, new source-only candidate

- First read state/findings/log; real WSL05:19:15UTC no researchprocess,
  available18890/19669MiB,swap0,GPU1653/16303MiB. Shared quota initially98/100%
  short/week; early followup94/99%, end66/95%, reset1791454677/1792041477.
  All usage is account-shared, not this task's exact fees. No purchase/redemption.
- Read B22/B23 registered comparisons and native PPO actor/critic/update/config.
  B22 short-screen Shared gain20.55%queue/8.85%delay disappeared in200ep
  confirmation; unsafe arms not strong safe comparators. B23 PPO was the
  queue/delay Pareto comparator in that evaluated set, not globally optimum.
  Old entry run.py/common.utils references nonexistent configs/agents; no
  global core edit or careless direct launch. New live adapter must audit
  actual configuration/observation/native mapping independently.
- Primary verified literature: official ICML2026 PMLR306/ebi26a informed
  asymmetric actor-critic; ICLR2025 C-MORL; NeurIPS2018 MGDA; ICML2022 ATS.
  Rejected repeated actor concat/gate and unsafe-teacher/oracle dependencies.
  Freeze NEW H32 PA/BH-PA-PPO: original-sized behavior-blind physical actor,
  three-return critic, zero-init12x3 style value branch, two-cost on-policy
  common-gradient step and actual sampled-update transaction guard.
- Create design/literature/protocol/roadmap/settings, typed new helper/tests/
  register/review scripts ONLY; originalagent/world/trainer and inputs unchanged.
  Disclosure: cost LEARNING objective changes, environment SchemeA reward does
  not. All16 network queue/delay broadcast and same-capacity current-label
  permutation required. Sourcefixturephysicaldim12 is not verifiedruntime dim.
- Command: python -u scripts/check_h32_architecture.py --prepare-and-check
  via Ubuntu-20.04 tc_cu128 environment. Registered05:34:58.741732UTC BEFORE tests;
  39fixturesPASS,finished05:35:14.296619UTC,8.031762232s runner/2.341s unittest.
  280original registered source/input/library hashes verified; no failures or
  traffic executed. Logs/registration/exclusive receipts underdbh_h32/architecture_v1.
- Command: python -u scripts/review_h32_architecture.py --run. Independent51
  dense1D-grid checks,explicit9x16x3 GAE sums/targets,all16 initial/common/missing
  checks and actual accepted/rejected Adam arithmetic.1033PASS/0FAIL,
  finished05:35:45.547061UTC,4.795384373s. Both nonemptyoptimizers and fullmodel
  rollback verified. Accepted fixture three losses1->.9986770749,KL4.8958645e-7;
  opposed-native-reward receipt explicitly REJECTED. Not traffic improvement.
- Scope0SUMOticks/0trafficupdates. H32B sourceimplementation next; freshtraffic
  smoke32101/32102 budgets/config/hashes must be separately registered before
  launching. Screen32201-03/32301-03,confirmation32401-03/32501-03,formal32601-05/
  32701-05 reserved UNREAD/UNAUTHORIZED. Old H24-H31/B24-B28 closed, all failures
  and forbidden oldseeds preserved; no original large audit/teacher retry.
- SAMEdbh automation_update returned ACTIVE, name/thread/30min schedule
  preserved; new prompt forbids old resurrection and advances only gatedH32B.
  Real05:38:10.432890UTC no researchprocess,18861/19669MiB available,swap0,
  GPU1632/16303MiB. Update state/findings andh32a_redesign_report.
  No final algorithm/global optimality/dual10% claim, no Word/PDF generated.

### 2026-10-08 06:08-06:50 UTC H32B1/B2 autonomous continuation

- First read state/findings/log; real06:08:14.508955UTC researchprocess0,
  WSL18913/19669MiB available,swap0,GPU1637/16303MiB. Account-wide quota
  remaining62%short/94%weekly; not this task's precise fee. No reset redemption.
- Added h32_on_policy_interface and external h32_native_ppo_boundary, native
  per-node dimensions/current-label views, broadcast original20tick targets,
  reset-aware immutable1024 rollout and real all16 transactions. No core edit.
- Command via Ubuntu-20.04 tc_cu128 python, actual research cwd:
  scripts/check_h32_rollout_interface.py --prepare-and-check.
  Import-only FAILED before tests at06:28:42.890966UTC,6.17053595s; frozen log
  `No SUMO in environment path`. Preserved, not overwritten/re-executed.
- Versioned import_environment_recovery1 registered prior hashes; SAME69
  assertions, SUMO_HOME=/usr/share/sumo and thread env only. Command
  scripts/check_h32_rollout_import_recovery1.py --prepare-and-check.
  66PASS/3ERROR, finished06:31:11.663938UTC,15.670305626s. Native1024 actual
  original optimizer test passed. Metric hand fixture-.1 vs true-.2 and
  vectorized fixture exact endpoint mismatch preserved as source faults.
- Bounded fixture_recovery2 registered06:34:33.904924UTC BEFORE execution.
  Original helper/model/tests byte-identical, only corrected fixture generators
  while retaining seed/dimensions/actions/budget/terminal masks/gates. Command
  scripts/check_h32_rollout_fixture_recovery2.py --prepare-and-check:
  SAME69PASS/0FAIL, finished06:34:59.844239UTC,22.742721529s,306 SHA protected.
- Command scripts/review_h32_rollout_fixture_recovery2.py --review.
  Explicit reset-aware forward sums/all1024 three-channel targets, native
  original optimizer accounting, four1024 shuffles and actual optimizer state
  counts:2277PASS/0FAIL,06:35:39.111728UTC,16.984997596s.64 source attempts,
  64committed/0notcommitted, native64steps/parameter. Bulk difference measured:
  3 endpoints,max5.960464477539063e-08,physical endpoints all EXACT.
- Source-only trafficupdates0. Separately implemented actual H32B2 runtime
  script/auditor/9configuration fixtures, protocol_native_probe_v1 and settings.
  Fresh32101/300s/600ticks/30actions/max1/CPU, NO FIT or learner updates.
  Command scripts/run_h32_native_probe.py --prepare registered
  06:45:39.297177UTC actual source/input/runtime/library SHA BEFORE traffic;
  nine fixturesPASS, preparation06:45:51.747091UTC. No traffic during prepare.
- Command scripts/run_h32_native_probe.py --run. Unique WSL-local claim,
  controller/child (child451 observed), all16 neutral greedy/native PPO template
  and behavior/permutation shadow outputs, original fixed routes/types/reward/
  phases, strict3s yellow, no trajectory intervention. Actual300s in9.080811293s,
 600ticks/30decisions/31frames,0trafficupdates/emptyoptimizer/buffer/frozenmodels.
- Actual dimension16 for every node; nominal38315/node,613040/all16 for each
  candidate arm. H32A dim12 counts remain historical fixture values, not real.
  Actual audit174341PASS/0FAIL,06:46:52.103582UTC. ControllerCOMPLETED
  06:46:53.075502UTC,child/audit rc0. Zero collision/teleport/phase-clock/route/type.
  Metric maxerror1.11e-16,feature2.90e-08,intent1.0/10510 observations/exclusions0.
  Signed speed-loss470negative local tick-node values retained; delay NOT s/car.
 95completed/660unfinished,109.073684s completed-only TT, not efficacy ranking.
- Separately recounted174341 actual check booleans,64 actual source receipts,
  four1024 row shuffles. No missing seed filled, no source audit blindly trusted.
  No entire old batch/audit/teacher rerun; all old closed/unread seeds preserved.
- State/findings andh32b_interface_progress_report updated. Next H32B3
  plan_genuine_update_probe_v1 fixes proposed native1024 real update exercise;
  actual harness/hash/budget registration still required. No next traffic yet.
  Complete H32B engineering/efficacy/behavior incremental and dual10% UNPROVEN.
- Real06:50:37UTC no active jobs; WSL18868available,swap0,GPU1638/16303MiB.
  Shared remaining38%short/90%weekly, reset1791454677/1792041477. No purchase or
  redemption. Existingdbh30min quiet-monitor cadence retained for next engineering
  implementation, not duplicate jobs. No Word/PDF or final optimality claim.

### 2026-10-08 07:04-07:23 UTC H32B3 registration

- Read state/findings/log; no actual research process. WSL18911/19669MiB available,
  swap0/GPU1634/16303MiB. Shared remaining29%short/89%weekly, not precise task cost.
- Added independent real-update runner/recording/auditor/protocol/settings/tests.
  Original core/model/guard unchanged. Command run_h32_genuine_update_probe.py
  --source-check froze files before tests:19/21PASS, error1/failure1 retained,
  finished07:17:47.135716UTC,10.768004793s; no traffic. Scalar NumPy carry fill
  failed to reset one-dimensional auditor; legal queue-value fixture also needed.
- Versioned run_h32_genuine_update_recording_recovery1.py --source-check:
  SAME21plus1 witness22PASS,07:22:31.158712UTC,11.427814457s. Independent new
  source review616PASS/0FAIL,07:22:41.570476UTC. Preserve all original failed files.
- Command run_h32_genuine_update_recording_recovery1.py --prepare froze actual
  source/config/input/library/NEW untrained initialization2026-10-08T07:23:00.297303Z.
  Four arms fresh32102, max2,88800maximumticks total, one1024round each, no
  partial flush. Source pass is NOT real traffic update/control efficacy.
- Prelaunch actual processes0,WSL18929available/swap0,GPU1641/16303MiB,
  local disk891GB available. Latest shared quota19%short/87%weekly. No purchases
  or reset redemption; healthy registered tasks will continue if quota declines.

### 2026-10-08 07:23-07:36 UTC H32B3 actual execution, negative audit and pause

- Executed frozen scripts/run_h32_genuine_update_recording_recovery1.py --run.
  Actual WSL-local controller336 initially, children417/418 native/PA followed
  by BH/permutation, max2CPU workers/one thread; original auditor480 after
  children. Actual source106/config/input/init20/library6/protected333 frozen;
  runtime/sync76hash checks allPASS. No core/model/guard/input edits in flight.
- Native PPO44.418100912s, PA50.457677697s, BH50.942786452s,
  permutation50.733480993s actual child wall time. All four first safety failures
  at seed32102/episode0/simulation1033.0s/vehicle1.89 teleport;2066ticks,
  103complete intervals,104frames each. Controller FAILED at
  2026-10-08T07:27:43.980561Z, all child returncodes1 and audit returncode1.
  No optimizer update or candidate attempt reached. Preserve all logs/raw/status.
- Original sequential streaming auditor: native862383PASS/5FAIL,
  PA862383PASS/5FAIL, BH862383PASS/5FAIL, permutation775921PASS/5FAIL.
  Total3363070PASS/20FAIL. Exactly five necessary failures per arm: complete
  budget, zero safety, one round,56residual and real updates. No unexpected
  arithmetic/clock/metric/route/type/phase/hash failed gate. Original FAIL kept.
- Registered protocol_failed_probe_receipt_review_v1 before new read-only review.
  Command scripts/review_h32_failed_probe_receipts.py --review. No full raw/audit
  rerun; bounded21-tail ticks/arm plus103small complete action rows/arm.
  Independent2802PASS/0FAIL at2026-10-08T07:30:39.475244Z verifies exact failures,
  checks-count arithmetic, hash preservation, source22/616 vs original19/21,
  no updates, native20tick reward/global queue/signed delay and equal actions.
- Receipt review explicitly restores censoring scope:1477CURRENT unfinished IDs
  per arm at finaltick. Partial completed trips/TT summary unavailable, not0.
  Last queue43.375/signed dimensionless delay0.33802442558192247 not evaluated
  endpoints.302negative local delay observations/arm preserved; intent1.0 with
  86462included current vehicle observations and0exclusions per arm.
- Decision: close this bounded initialization engineering direction; do not
  infer trained PA/BH failure or absent behavior effect. No safe trained/control
  gain or dual10% evidence; no missing results filled or failed seeds repeated.
  B3actual8264ticks, H32total8864ticks includingB2; actual learning updates0.
- Updated existingdbh (same name/thread/destination/30min recurrence preserved)
  via automation_update statusPAUSED; tool confirmed automationIddbh/statusPAUSED.
  No duplicate automation. No new registered independently evidenced successor,
  no screen/confirmation/formal allowed and reserved seeds remain unread.
- Real final07:36:11UTC WSL process listing has no controller/child/auditor/
  reviewer/run.py; WSLavailable18903/19669MiB/swap0 andGPU1635/16303MiB.
  Shared account07:30:40UTC remaining14%short/87%weekly, resets
  1791454677/1792041477; consumption delta is NOT precise task cost.
  No quota purchase/redemption, new high-consumption work or Word/PDF generation.
- Updated state/findings, wrote h32b3_negative_evidence_stop_report.md. Final
  negative report distinguishes source engineering recovery, native initialization
  safety failure and wholly untested trained control/behavior benefit.

## 2026-10-08 H33A: Failure-Informed SD-PPO/BH-SD-PPO Source Registration

- Trigger: explicit human request to redesign from accumulated failures.
  Read state/findings/log and targeted old source/reports, not new simulation or
  old heldout fitting. Initially no live research process; shared quota64%short/
  79%weekly. Repository has no .git metadata; no git rollback/commit attempted.
- Scoped history audit: pressure-logit residual failed H10; B22screen gains did
  not reproduce; H24planner gain is not behavior increment; H28style-headway
  prediction failed; H29unsafe/incomplete; H30identity replay failed; H31teacher
  failed but policy untrained; H32four equal untrained actions teleported before
  any update. These are different failure types, not a universal behavior refutation.
- Verified primary literature: CoRL2024/PMLR270 CASE, ICML2025/PMLR267 MICE,
  invalid-action-masking FLAIRS35/arXiv2006.14171, ICML2022/PMLR162 Advanced-XLight
  and official SUMO teleport documentation. Borrowed only bounded motivation;
  no theorem/performance/physical-safety transfer. URLs in literature_audit_v1.md.
- Wrote H33design/source protocol/settings/PLAN_ONLY roadmap before tests, plus
  typed service_deficit_ppo.py,33fixtures and independent checker/reviewer.
  Fixed10sminimum green/120sno-discharge/.9receiver threshold, source seed33100,
  CPUone thread, each subprocess<=180s; exclusive output, no traffic authorization.
  All9source/config/docs,90protected core/input files and2library __init__ files
  hashed at2026-10-08T15:53:53.482923UTC. No edits after source freeze.
- Actual command:
  `wsl -d Ubuntu-20.04 --cd /mnt/e/OneDrive/.../LibSignal-master -- /home/lee/anaconda3/envs/tc_cu128/bin/python scripts/check_h33_architecture.py --check`
  Full argv/root recorded in architecture_v1/registration.json/source_summary.json.
  Fixture process8.789605178s, review process2.597169229s, total11.852323683s,
  finished15:54:08.787789UTC.33/33tests and1674/0independent checks PASS.
  Review own equation/static elapsed0.847840615s distinct from subprocess time.
  No errors/recovery/timeout, original outputs retained and exclusive.
- Source verified masked sampling probabilities/entropy/clipping/gradients,
  singleton0actorgradient, immutable receipts, actual software Adam, causal
  no-discharge counter equations, support/infeasibility rules and missing0/
  permutation preservation. These are synthetic source updates, not traffic.
 42629nominal parameters/node,682064/all16; exact common initial parity.
- ElementTree static audit16TLS/4native greens,192connections/64no protected-G.
  Native yellows3s retained. No static-to-runtime coverage claim, no claim every
  movement is controllable. Source report clarifies oldest-first/no-skip rule;
  no frozen source/settings edited to avoid infeasibility. Fresh live gate must
  stop on unsupported mappings/conflicts or any native safety error.
- Wrote h33a_redesign_report, updated latest state/new h33 section, appended
  findings. H32historical paused state/evidence preserved.0new sim/trafficupdates,
  no screen/confirmation/formal, all old/new reserved seeds unread.
- Updated SAMEdbh via automation_update to ACTIVE for new H33human authorization,
  preserved name/thread/destination and30min recurrence/quiet policy; toolconfirmed.
  Only bounded next causal source implementation plus separate actual registration
  authorized, not immediate traffic/training. No duplicate monitor.
- Final real15:58:05UTC no research controller/child/auditor/reviewer/run.py;
  WSLavailable18880/19669MiB,swap0; GPUshared3452/16303MiB,13%utilization.
  Shared remaining48%short/76%weekly, resets1791477908/1792041477; delta from
 64%/79%is account-wide, not task precise expense. No purchase/redemption.
  No Word/PDF, forced10% or global-optimality claim. Next actual source-only
  telemetry work may proceed; traffic needs its own frozen live protocol first.

## 2026-10-08 H33B registered causal interface and full-horizon gate closure

- Read state/findings/log, actual repo/native source and real WSL processes/resources;
  no existing batch. Account remaining43%short/76%weekly initially. Provided the
  required directory/entry/config/modification/risk scan before source edits.
  Consulted autoresearch instructions and official SUMO lane-occupancy API docs.
- Implemented h33_causal_telemetry.py,16fixtures, explicit source reviewer/checker,
  protocol_causal_source_v1/settings. No engine, core-agent/world/trainer or original
  route input edits. Pure ticks require exact0.5s consecutive clocks, actual internal
  via attribution, current firstTLS completeness, cumulative observed duration,
  receiver percentage normalization. No future route continuation in features.
- Executed once with actual interpreter/root:
  `wsl -d Ubuntu-20.04 --cd /mnt/e/OneDrive/.../LibSignal-master -- /home/lee/anaconda3/envs/tc_cu128/bin/python scripts/check_h33_causal_source.py --check`
  H33B1 freeze101protected+6source,16testsPASS, explicit889checksPASS/0FAIL.
  Source subprocess5.994398825s+review3.181928591s; total10.170585903s;
  finished16:39:12.341708UTC,0traffic. Prior H33A was not rerun/edited.
- Before any simulation separately wrote actual H33B2 protocol/settings, guarded
  untrained runner,8configuration/formula tests and independent streaming auditor.
  Frozen fresh33101,1800s/3600ticks/180intervals/all16,oneCPUworker,0optimization;
  maxwall1200s/source180s/audit240s. WSL-local state/output prevents old Windows
  file-lock environment reuse. Original native PPO1024/4epochs/64batch preserved.
- Actual command:
  `wsl -d Ubuntu-20.04 --cd /mnt/e/OneDrive/.../LibSignal-master -- env SUMO_HOME=/usr/share/sumo CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/lee/anaconda3/envs/tc_cu128/bin/python -u scripts/run_h33_live_gate.py --run`
  Actual SHA freeze17:00:03.296352UTC,111actual/107protected/6library/7runtime
  input+initialization entries. Source tests8/8PASS before child. WSLcontroller451
  claimedchild454 underexclusive flock. Healthy420sprogress was only monitored;
  no duplicated job/audit/source/config edits while controller active.
- Child stopped17:01:46.647799UTC at910s,after1820actual/encoded ticks,91complete
  intervals,0updates. Governor oldest-overdue J7:9 queue8/no-discharge136.5s exceeded
  frozen120s and has no native protectedG. Exception GovernorInfeasible retained;
  no threshold/support/seed change, no retry or arbitrary horizon shortening.
  Partial0collision/teleport/intent failures,4592actualvia crossings; entire native
  warning log retained. This is feasibility failure, not resource/engineering crash.
- Controller synchronized17raw/result/input/metadata/initialization receipt hashes
  and serially invoked frozen audit_h33_live_gate.py. Reviewer independently rebuilt
  actual tick/phase/yellow/queue/signed delay/events/clocks/labels/cachedsupport/
  explicitweights/logp/nativeper-tick20tickSchemeA/route/type/hash andzerooptimization.
  16298456scalarchecksPASS/0FAIL. Gate FAIL retained; source/math PASS not safety PASS.
  Childexit1/auditexit0, controllerfinished17:02:40.112630UTC; run87.312275177s,
  audit37.508209146s. All original frozen files/outputs retained unchanged.
- Only after controller/auditor ended, added and executed once
  `python scripts/review_h33_gate_closure.py` using sameWSLinterpreter/root.
  Small closure check259PASS/0FAIL: row/category/hash accounting, J7:9lastreset773.5,
  no-discharge910-773.5=136.5, phase characterss/s/s/s, oldestfirst andcurrentphase,
  all4592events,0updates and1451unfinished IDs. Not another old/big batch audit.
  Original connection record, current phase and failed movement saved independently.
- Kept941completed nativeTT316.5239107332625s,1451unfinished/censoring and287negative
  signed-delay rows. Partial means are accounting only, never full-horizon gains.
  Did not refit, rank reward, enter reserved updates/holdouts/formal or claim dual10%.
- Wrote h33b_negative_evidence_stop_report, updatedstate/currentstage/constraints,
  appended findings/log. Closure means protected-only urgency rule failed against
  a permissive movement, not proof SUMO cannot legally serve it or learned BH fails.
  No independent supported registered successor: paused SAMEdbh via tool preserving
  name/thread/destination/30min schedule and quiet intent; no duplicate automation.
- Real17:06:21UTC allresearchprocesses0; WSLavailable18912/19669MiB,swap0;
  sharedGPU1772/16303MiB,2%. Remainingquota86%short/72%weekly, currentresets
  1791496113/1792041477. Earlier43/76->37/75 then shortwindowreset93/73->86/72;
  account shared changes not task exact spending. No purchase/redemption. No Word/PDF.

## 2026-10-09 H34 continuation and source gate

- Read state/findings/log and inspected real WSL processes: no running old batch.
  Available18892/19669MiB,swap0, sharedGPU893/16303MiB4%; not host40GB assumption.
  Account short53%/weekly64% remaining at08:46UTC,47%/63% at08:55UTC;
  reset1791545848/1792041477, shared change not task exact cost. No purchase.
- Human continuation plus immutable native topology supplies a new bounded
  hypothesis after H33 closure. Read official SUMO `s`, request-bit and separate
  TLS/junction-index definitions. No old partial outcome used to tune a coefficient,
  deadline or architecture. Original H33 unchanged/closed, no33101retry.
- Registered source software34100 (not traffic). Executed once in actual root:
  `wsl -d Ubuntu-20.04 --cd <actual-root> -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /home/lee/anaconda3/envs/tc_cu128/bin/python scripts/check_h34_source_domain.py --check`.
  New7source/input hashes,4sumolib hashes and inherited H33 groups verified before/
  after. 20/20fixtures(4.757s),2293independentchecks(2.239s),0fail; sourcefinished
  08:46:47.245578UTC. Native128direct/64invariant/0unsupported. Zero traffic.
- Added separately registered H34B protocol/settings/new runner/streaming auditor/
  10configuration fixtures. Fresh34101full1800sall16oneworker, zerooptimization;
  tests and actual initialization/input/library hashes must freeze before ticks.
  All invariants retained with every-tick alarms, not hidden queues or safe-shield
  claim. Same original SchemeA/metrics/route/types/phases. Source PASS is not gain.
  Next execute new full gate once; any necessary failure remains negative evidence.

## 2026-10-09 H34B execution, independent closure and stop

- Executed once with actualroot/WSLenv/threadlimits:
  `SUMO_HOME=/usr/share/sumo python -u scripts/run_h34_live_gate.py --run`.
  Actualinterpreter /home/lee/anaconda3/envs/tc_cu128/bin/python.
  Registration08:56:31.102282UTC; actualconfiguration10fixturesPASS beforeticks.
  ControllerWSL350/child450, unique/home/lee/dbh_h34_runtime/full_horizon_gate_v1,
  lock/atomicclaim/inputinitSHA. No oldrunner/oldbatch executed; reuse only frozen
  pure serialization/telemetry/reference-arithmetic helpers, originals unchanged.
- Fullregistered1800s gate stopped1658.5s on native teleport12.102; runtimewarning
  waitedyield on-E12_2 internallytimestamp1658.00. Rawoffendingtickflushed before
  safetycheck. 3317raw/3316encoded/165fullintervals/166decisions,0updates; retained
  allfailedpartial data/1969unfinished/2299completed, no invented residual ticks.
  Method necessary safety FAIL not engineering/resource exhaustion. No retry.
- Run209.846727523s; childfinished09:00:19.768234UTC. Controller synchronized17SHA
  receipts then serially invoked ONLY NEW audit_h34_live_gate.py (WSL585), never
  old H33audit main. Streamraw arithmetic39530917PASS/0FAIL; necessaryFAIL remains.
  Audit86.378611972s; controller09:02:19.613172UTC childexit1/auditexit0. No active
  frozen file edits or concurrent auditor/restarts while batch/auditor running.
- After controller ended, added/executed once `python scripts/review_h34_gate_closure.py`,
  312PASS/0FAIL. Crosscheckedoriginal failure/count sums/allfrozen andsyncSHA,
  rawlast22ticks,route/type warning/arrival/unfinished/nooptimization. This is
  postclosure new-data crosscheck, not old repeated full audit.
- Additional targeted read of LAST newtelemetry/status andlastdecision:
  J16:5no-discharge299.5s,6stopped,oldest713s,receiver0 at1658.0; lastdecision1650
  choseJ16:8 maskonly3, finalbeforeeventgreen3age245s/J16:5red. Completecausality
  UNKNOWN; preservewitness, no heldoutfit or new gate tuning. No trained/BH proof.
- Wrote complete negative/stop report, updatedstate/findings/log; no34102/screen/
  formal authorized. Retained H33closure andallold retired/formal restrictions.
  Same dbh remainspaused and updated toH34closure; no duplicateautomation.
  Postreviewresource0researchprocess/19007available19669MiB/swap0/GPU865of16303
  MiB3%, sharedquota36%short61%weekly/reset1791545848/1792041477. Shareddrops from
  prior69/66 then53/64->47/63->36/61 are account-wide, not task exact expense.
  No purchase/reset redemption, reward ranking, fabricated benefit or Word/PDF.

## 2026-10-12 H35 human mechanism authorization and source implementation

- Firstreadstate/findings/log, realWSLprocesses0;available18901/19669MiB,swap0;
  sharedGPU2731/16303MiB7%. Accountshort98%/weekly87%remaining reset1791825797/
  1792394363;sharedwindows not taskexactcost, no purchase/redemption.
- User requested following the individualbehavior->arrival/start/release->signal
  efficiencychain, not just more modules. Inspectedoriginalagent/world/trainer/
  fixedtime30/maxpressure10 configs, existinggrid provider and immutablevTypes.
  Scannedentry/tree/configs/files/risks beforeedits. Twoinitialreadcommands used
  nonexistentconfigs/agents glob paths; inspected actualconfigs/tsc instead,
  no core/config repair or runtime launched from that mistaken documentation.
- Reviewedprimary ICAPS2012 schedule-driven coordination andSUMO model/vehicle
  documentation. RecordedsourceURLs/limits inH35design;not claiming a new arrival
  scheduling concept, calibratedreal labels, startup=tau, or borrowed percentages.
- RegisteredH35settings/protocol BEFOREdata:23physical/3optionalstyle, 10s horizon,
  currentgeometrycohorts only, nativeMPcollector, all16same demand/route/types/reward/
  fourphases. 18fixedHGB supervisedmodels, traincap100000outcome-independentSHA.
  Predictionrelease-countMAE gate5%pairedmean/bothpositive/beatpermutation/Brier
  nonworse/false-release<=2pp;coveragegatesfixed. Gateisnotphysicalefficiency10%.
- Executed onceactualWSLroot withCPUthreadlimits:
  `/home/lee/anaconda3/envs/tc_cu128/bin/python scripts/check_h35_source.py`.
  14tests/1602independentchecksPASS,sourcefinished12:45:35.275601UTC,0traffic.
  OldH34inheritedhashesunchanged; preservedsource freeze. Added separately hashed
  runtime/auditor/fit/configfixtures;newtraffic willfreezeactualinputs/libs first.
- Prospectiveactualcommand `SUMO_HOME=/usr/share/sumo python -u scripts/run_h35_prediction.py --run`.
  Source/runtimegate ->fresh35100smoke ->35101/02train+35103calib<=2workers ->fitonce
  andSHAfreeze ->35201/02heldout;stagefailurestopswithoriginalreceipts, no autoretry.
  Closedloop35301-03 andallconfirmation/formal remainPLAN_ONLY/notauthorized.

- OriginalH35registration freezednew/runtime before source7configtestsPASS,
  but35100childfailed0recordedticks ondictlayout/nativeobserverattribute contract;
  originalauditfailedmissinginitial_tick. Preserve allv1residues; don'tclaimmethodFAIL.
  Localruntime_recovery1 copiedversions mechanically thenappliedonlytypedboundary/
  freshsmoke35110/newpaths. Originalfilesbyteunchanged, originalfailedregistration
  andsource SHAprotected.9newcontractfixturesPASS beforetraffic; smoke600ticks/
  3045rows/958457independentchecksPASS. No oldsmokeretry.
- RegisterednativeMPtrain35101/02/calib35103 stopped at565/505/571.5s onteleport1
  each. Auditors verified2899655/2394832/2951131scalarchecksPASS, raw/unfinished/
  censoredpartialrecordskept. FullcontrollerSTOPPED_COLLECTION_FAILURE13:07:31.112688UTC,
  nofitandoldholdout35201/02 unread. Last35101car10.10 hadredJ21:8beforeevent;
  completeyieldrootcausalityunknown. Collectorunsafe isnotpredictorrefutation.
- RegisteredONEdata-collectionalternative, notposthocmodel/gateoptimization:
  protocol_fixedtime_collection_v1, originalagentFixedTime/originalnative30ssetting,
  samefouractions/yellow/reward/OD/route/types/demand andallthreepredictivearms.
  Fresh35120smoke/train35121/22/calib35123/holdout35221/22. Only afterqualified
  fullcollectionfitonce;profileSHA-before-heldout. Noqualifiedolddatareused.
- Actualcommand `python -u scripts/run_h35_prediction_fixedtime_v1.py --run` in
  sameWSLroot/env CPU1thread,max2. Registration13:14:08.538516UTC;9runtimefixtures
  plus1146145smokechecksPASS,600ticks. ControllerWSL344withcommandidentity (PID
  alone notidentity);trainchildren456/457. StatusTRAIN_CALIBRATION_COLLECTION,
  noRLupdates,noefficacy. Source/native FixedTimeadapter andallpriorfailureSHA frozen.
- ResumedSAMEdbh monitorACTIVE/30min viaMCP, preservingname/thread/quietintent/
  oldretiredformals andscientificlimits;updatedprompttoCURRENTfixedtime paths,
  notoldfailedMPscript. No duplicateautomation. MetadataTOMLread attemptedvia
  unavailabletoml module thenreadexistingquotedprompt withJSONparser;no install,
  effectontrafficorquota. Preservedwholepriorpromptandappendedsupersedingstate.

- FixedTime rawcompletion6/6 (smoke+2train+calib+2holdout), allqualified. Native
  source/rawindependentreviewPASS checks1146145/21742469/21824320/21756548/
  21757971/21875169,0fail.18600newticks,0RLupdates;priorMP3883+original0 retained.
  One fit196495rows,calib98152,18models32.900765257s andSHAfreeze beforeheldout.
  Heldout35221/22 each1800s with98121/98954rows; nooldformal/heldouttracesread.
- Controllerfinished13:30:54.313257UTC, FAIL_REGISTERED_PREDICTION_GATE withactual
  pairedrelease-count improvement0/0%,not5%,BHnotbeatperm. Allfivearrival/release/
  starteventheads don'tsplitstyle;onlystartup-time6style splitsandworseerror.
  Perseedmath usespairedpercentage,notgrandmeans. Noefficiencyclaim/controllaunch.
- After controllerfinished, executedonce `python scripts/review_h35_prediction_outcome.py`:
  4303math/treeforward/input/rowSHA/calib/chronologychecksPASS,18metadataFAIL because
  expectedget_params dict omittedactualinstalledquantile=None. Originalreceipts
  retained. Newreview_h35_prediction_outcome_recovery1 addsONLYthatdefault field,
  freezesoldreviewfailure, executesreadonlysamefullchecks4324PASS/0FAIL. No
  model/data/label/gate/safety change ornewfitting/simulation. Allstyleinputsnonzero.
- WroteH35complete scopedsummaryreport;CURRENTwordclassificationlabelgain0 isnot
  refutationofindividualmotion prediction orbehavior physics,notcontrolbenefit.
  H35model/gates/heldoutsclosed;noregisteredlongtrainingauthorizedfromitsFAIL.
- Usermechanism'sfullroadscale hadnotbeentested. XMLsource-only immutablegeometry
  beforeanyH36data:192incominglanes median982.475m/free70.7325414s,max122.9669s.
  Ceilto10s=80s prospectivelyderived,noH35errorwindowsearch. RegisteredONEH36
  supplementaryhypothesisfullcurrentroad>200m;sameHGBsettings6modelsplanned,
  physical23+knownFTplan2+optionalstyle3, no neuralarchitectureaddition.
- Executed `python scripts/check_h36_source.py` withsameWSLroot/SUMO_HOME/thread1.
  10testsPASS,includingactualNativeFixedTimeAgent+Worldstrictsource mocked24clock
  casesx160halfsteps. Sourcefinished14:03:00.256976UTC,0traffic,allpriorH35source/
  model/negativeoutcomeSHA protected. Reserved36100/36101-02/36103/36201-02UNRUN;
  liveharnessnotready. SourcePASSonly permitsimplementationandseparateactualfreeze.
- MaintainSAMEdbhACTIVEforH36nextwork, notpausedoldcommandrestarts. NoWord/PDF,
  nofaked10%/optimality/noacceptedpaperclaim. Predictiontestsarepreliminaryn2,
  fixedsamevehicles/routes/types, notdriver-heldout/networkgeneralization.

- H36B added long_arrival_telemetry.py, independentrun/audit scripts,15fixtures,
  protocol_live_smoke_v1 andsettings BEFORE newtraffic. Nativecore/frozenH35/H36A
  source untouched. Purecurrent fullroad scope,leadercap200,knownFT80plan,
  separateoverlapping initialcohorts, no futurevehicles/intentrealizationfeatures.
- Actual command `python -u scripts/run_h36_live_smoke.py --run` inWSLtc_cu128/
  SUMO_HOME/thread1. Frozen14:39:17.746971UTC; fresh36100/300s,controller336
  historicalidentity. Source15PASS thenchildrealtraffic600ticks,8.435506529s wall.
  RawcompletioncopiedWSLlocaloutput withSHA, serialaudit6.531104142s:
  1291365PASS/0FAIL including245952knownplan/sourceclock and215040actualplanframe
  scalarchecks. Twelvecompletecohorts/1485rows/1041arrivals/444censored. Zero
  nativecollision/teleport/route/type/phase failures,0RL/fit/weightchange/optimizer/
  buffers;420negative signedlocaldelay retained,118tripscomplete/636unfinished.
- Controllerended14:39:59.771345UTC LIVE_SMOKE_PASS, not fullpredictionPASS.
  Separate readonly `python scripts/check_h36_smoke_accounting.py`5996PASS/0FAIL
  crossreceipts/labels/cohortstarts/clock/count/style/hash arithmetic. No bigaudit
  duplicate/live rerun/refit. Created h36_live_smoke_report.md; nextfullstage must
  implement/testand separatelyfreeze sixmodel long80s pipeline beforefreshtrain/
  calib/heldout. Current36100consumed andnoactivebatch; reserved36101/02/36103/
  36201/02UNRUN. SAMEdbhACTIVE30min, no duplicateautomation. Lastsharedquota51%
  short/79%weeklyremaining, sharednotprecisetaskcost. NoWord/PDF/controlclaims.
- Finalrealprocesscheck noH35/H36/run.py/controller matchingWSLprocess;available
  18922MiB/swap0. SAMEdbhTOML ACTIVE30min/samethread confirmed. Accountquota
  final41%short/78%weeklyremaining(reset1791825799/1792394365); earlier51/79 to
  final41/78 is sharedaccountdelta, NOT precise taskfees. Epiloguerecorded six
  newDAGnodes/threeclaims with humanmechanism vs AIwindows/models distinguished;
  state/DAG/session YAML allparsePASS. FullH36fitcollection stillNOTrunning.

- Heartbeat resumes actual state/process/quota, noactivebatch atstart. Implemented
  H36fullprediction newversion files, no frozenH36A/B changes. Mechanicallycopied
  previouslive run/audit boundary into newfullstageversions then apply_patch
  changedonlyregisteredbudget/seeds/metadata/fullstageflow; reusedpurecausal
  cohorts/nativehelpers, didnotrewrite agent/world/trainer. Newsix-model80s helper,
  fitter/evaluator andindependentreviewer notoldH35clipped10smodel.
- Newsource18fixturesPASS, sixactualHGBfixturemodels plusindependentexplicit
  tree arithmetic, batchstop afterfailure, missingexactphysicalfallback,28dim,
  percurrent-phase fittingcoverage, SHAselection andpairedimprovementunits. These
  softwarefits are NOTtraffic/outcome evidence. Fullprotocolfrozenactualinputs/
  config/scripts/tests/auditor/reviewer/libs/SHA15:09:44.573954UTC beforenewtraffic.
- Actual command `python -u scripts/run_h36_prediction.py --run` inWSLtc_cu128/
  SUMO_HOME/thread1/CUDAempty. Globalcontroller325 withregisteredfreshchildren
  419seed36101/420seed36102,initialrealcheck17752MiBavailable/swap0. Max2frozen,
 5runs1800seach/18000ticks,total0RLupdates; futurecalib36103thenonce6modelSHA
  beforefreshheldout36201/02. Budgetincludesfeature/raw/audit/modelwalltime.
- Sourcefixtures16firstPASS then18afterexplicit exactmodel/coveragevalidator and
  pending-taskstop tests (allbeforeactualfreeze/data). readonlyPowerShellsessions
  90511/10973 were delayed butcompleted, notexperimentworkers. Noengineering
  failure/seedretried. Sharedquota31%short/76%weeklyremaining, sharednotprecise
  taskfees; previous40/78initial to31/76current is account-wide deltaonly.
- 15:16UTC lightmonitor showsboth36101/36102COMPLETE+rawauditPASS,3600ticks/
  87cohorts each,rows41620/41616,events21526/21522,censored20094/20094;
  zero collision/teleport/route/type/phase errors. Auditwall71.786/72.526s.
  Freshcalib36103actualchild472 reached1680s,controller325healthy; no duplicate
  auditor/source edits/newhypotheses/heldoutpeek. Metrics merelycollection
  accounting, notcontrolperformance. Updatetrainingstatusincrementally.
- 15:19:57UTC lightmonitor confirmsfullfitprofile frozen15:17:42.270866UTC,
  SHA40e2336fa0cf79a021ec4c5c5451d62f678db2eb724d94a07e52619a12cd33f5.
  Sixheadsoncefit83,236selected=all83,236freshtrainingrows,41,579freshcalibrows,
  selectedkeysSHA94877fef0be484b6e3547cd1be7cd1f22019b75b2ee0f8215c73885263192886.
  Newheldout36201/36202 actualchildren564/563 each1780s/86cohorts; controller325
  healthy. No heldoutrowpeek/tuning/bigreviewdup; forthcomingactualeval/review
  willapplyoriginal5%/paired/coverage/Brier/falsecostgates, notcontrolclaim.
- Fullcontrollercompleted15:22:11.150028UTC,all5COMPLETE/rawPASS. Total18000ticks/
  435cohorts/208013initialrecords,107517arrival/100496censored;no removedseeds or
  nativecollision/teleport/route/type/phase violations,1680negative localdelay
  andeveryunfinished retained. Totalrawscalar98560710PASS/0FAIL; no newcoreedit.
- Evaluationcode0means analysisexecutedsuccessfully, NOTgatePASS: originalFAIL
  because36201/36202BHgains0/0%,mean0 andnotbeatplacebo. Allthreearms restricted
  MAE7.102140016298059/7.0089083140528246s; Brier/falsecost differences0.
  Registeredindependentactualtree/selection/calib/coverage/pairedgate2150PASS/0FAIL.
- Afterallprocessesended,smallnewreadonly check_h36_prediction_closure.py102
  checksPASS/0FAIL,withoutbigreviewrerun. Actualstylebinarybins[2,2,2] vsphysical
  [1,1,1] and0style splits onallheads confirminputpresent butnoincrement.
  Closurefinished15:25:30.479644UTC; preservedprofile/data/gates andeveryseed.
- ONEH36supplementclosed; no independently evidencednewboundedcandidate.
  UpdatedSAMEdbhPAUSED viaMCP, name/thread/RRULE/objectives/constraints preserved,
  no duplicateautomation. Full/negative reports saved,stateupdated,36201/02
  retiredfromrefit/tuning/selection. No control/RL/200ep/formal authorized,
  noWord/PDF or globaloptimal/10% claim. Latestsharedquota22%short/75%weekly,
  WSL18871MiBavailable/swap0, no H36process; pause isscientific notquota.
- Finalreceipt/provenancebookkeeping complete: sameTOMLdbhPAUSED/samethread/
  30minschedule confirmed, reportfilesexist; state/DAG/session YAMLparsePASS.
  NoH35/H36/run.py/controller realWSLprocess,18927MiBavailable/swap0. Finalshared
  quota16%short/74%weekly(reset1791825797/1792394363), initial40/78 to16/74
  account-widechange NOTprecise taskcost. No newhighconsumeimplementation/sim
  aftercompletedboundedstop. EpilogueN95-N97/C46-C47 preserveshumanmechanism
  separatelyfromAIregisteredparameters; C45controlquestion remainsUNTESTED.

## 2026-10-13 H37 fresh decision-centered bound source and smoke registration

- Read actualstate/findings/log; no real WSL research processes, available18903
  MiB/swap0, GPU2616/16303MiB3%. Accountshared short92%/weekly71% remaining,
  reset1791866463/1792394363. Shared account use is not exact task cost.
- Read autoresearch/brainstorming skills; source structured net/vType audit and
  SUMO1.19 official maxNextSpeed/current getters ground ONE new mechanism.
  No old data or formal/retired heldouts used, no old batch or large audit rerun.
- Added H37source protocol, pure one-sided temporal envelope,10fixtures and
  source checker. Command `python scripts/check_h37_source.py` registered before
  source tests:428PASS/0FAIL finished2026-10-12T23:54:14.354264UTC,0traffic.
- Added separately scoped fresh smoke protocol/settings/current-getter harness/
  streaming independent auditor. Runtime8fixturesPASS; no oracle/mutation,
  current tuple permutation preserves missing positions. All18fixtures required
  in actual preparation before source/config/input/library/runtime SHA freeze.
- One combined record patch failed context verification before any write;
  reapplied with actual exact context. No evidence or frozen source changed.
- Next actualcommand `python -u scripts/run_h37_shadow.py --stage live_smoke
  --run`; onefresh37100/300s,0RL/fit, all16 native FixedTime actions unmodified.
  Full37101/02 remain unrun pending live qualification and separate registration.
- Actualsmoke controller331 registeredpredata,30windows completed; no repeated
  sourcecheck/live or concurrentauditor. Controllerfinished00:02:47.680832UTC
  SHADOW_SMOKE_PASS; actual2012339independentchecksPASS/0FAIL,0safety/bound/
  mapping/hash issues;4additionalcorrectindividual vs2perm,3nodes,368eligible
  windows. 7.239s sim/4.153s audit,121completed/634unfinished,331negative delay.
- Added separatefullvalidationprotocol/settings before new37101/02traffic;
  thresholds from originalsourceprotocol unchanged. Sequentialoneworker
  each1800s total7200ticks; source/nativegetter/runtime/auditor code unchanged.
  Next `python -u scripts/run_h37_shadow.py --stage validation --run`.
- Actualfull registration00:04:22.619626UTC; controller341/firstchild430 checked
  realWSL at1210/1800s, secondseedpending. No duplicate launch/audit/edits to
  frozenfiles. Corrected mutable smoke timestamp from guessed draft to actual
  registration00:02:22.147691UTC, originalregistration untouched.
- SAMEdbh toolresumedACTIVE30min/samename/thread, cohesiveH37prompt preserves
  closed directions/retired unreadseeds/fixedinputs/quietintent/boundedstop.
  Latestsharedquota83%short/70%weekly vs92/71 earlier;account-wide nottaskfees.
- Firstfresh37101 rawqualification complete37257911PASS/0FAIL; individual
  additional4 vsperm5,on4nodes. This necessaryfull-leverage gate alreadyfails,
  not a safety/engineering failure. Second37102 child477 independentlyrunning
  at610/1800s; complete registeredpairs without extra seeds or thresholdchanges.
- Second37102 actual3600ticks/180windows and37141558independent rawchecksPASS,
  individualextra4 vsperm4,on3nodes,0false/native safety/hash/bound violations.
  OriginalfullgateFAIL bothseeds; controllerended00:10:35.583954UTC. No recovery,
  extra seeds, parameter/window/gate changes, actualcontrol or predictionfit.
- Afterallprocessescomplete added NEWreadonly check_h37_result_accounting.py,
  command `python scripts/check_h37_result_accounting.py`,1495PASS/0FAIL ended
 00:11:51.045130UTC. Rebuildwindows/actualcrossing/counts/nodegate/originalSHA;
  no olddatafit, reruntraffic, bighistoricaudit or frozen source edits.
- Each2160eligiblewindows,extra4=.185185%incidenceNOTcontrolgain. Fullsim
 105.383/105.423s,audit64.559/65.922s;native safe/allunfinished1590/1581 and
 negative signedrows275/354 retained. Totalnewtraffic7800ticks including600
 smoke. RealWSL noH37researchprocess aftercontroller,available18923MiB/swap0.
- Savedfull H37summary/negative report; updatedstate toclosed boundedcandidate,
 retired37100/37101/37102, noactionvalue/control authorization. Nextpause SAME
 dbh tool andsaveauditableprovenance, notblindlysweep or report false success.
- SAMEdbh PAUSED toolconfirmed; latestclosed-H37 prefix preserves olderprompt
  boundaries/name/thread/30minRRULE, no duplicateautomation. Latestaccountshared
  quota77%short/69%weeklyremaining reset1791866463/1792394363;initialobserved
 92/71 to77/69 isshared change nottask exactfees. Pause scientific, notquota.
- Coretask complete beforeARAloaded. Post-task epiloguedistinguishes humanC45
  mechanism fromAIH37specificformulas/gates;5DAGnodesN98-N102 andclaimsC48/C49
  source/runtime/scopednegative provenance captured. Stagingempty,nomaturity
  promotions. OnePowerShell/bash inlineYAMLcheck quoting failed beforeparse;
  directWSLcommand parsesresearch-state successfully, no researchartifact edit.
- Finalall4 YAMLparsePASS, sameautomationTOML PAUSED/samethread/30min confirmed.
  RealWSL noH37/run.py/controllerprocess,available18919MiB/swap0. HostGitdiff
  unavailable becauseactual directory isnotGitworktree; frozenSHA verification
  provides immutableinput/source checks, no Gitcomparisonclaimed. NoWord/PDF.
