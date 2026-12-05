# H29D Common Temporal-Reward and Baseline Harness Preflight

Registered before new simulator/harness implementation. H29C passed34 software
tests and209 raw engineering checks on fresh1811. This is NOT a control or baseline
ranking result. Previous1810 failures and their95% physical-attribution gate stay
failed. Do not rerun1810/1811, retired heldouts or formal1701-1705.

## Source Finding and Falsifiable Question

Native trainer/tsc_trainer.py evaluates reward on EACH of20 world steps and takes
their mean. H29B/C tested native Scheme A algebra only at the END of that interval.
Pointwise equality is not temporal reward-adapter equivalence. No reward formula
was changed, but the smoke update targets do not establish matched-baseline
compatibility. Preserve them as engineering evidence, not comparative results.

Question: can a separate harness reproduce unchanged native PPO/MaxPressure,
neutral N-MPC and the two frozen H29 arms, on the same world/timing/metric boundary,
with true per-tick reward averaging and no hidden tuning or policy modification?

## Frozen Five-Arm Engineering Smoke

- Fresh seed1812 ONLY, paired across PPO, MaxPressure, neutral N-MPC,
  APC-DDQN and BH-APC-DDQN. Not a screening seed.
- Learned arms: one300s train +300s greedy evaluation; stateless MP/N-MPC:
  one300s evaluation, no meaningless repeated training episodes.
- Step0.5s, control20ticks,3s strict yellow, fixed same Changsha net/route/vTypes,
  demand1.0, all16 nodes and native4 actions. No route/speed actions.
- Candidate architecture/parameters/features and all DDQN optimizer settings
  unchanged from intended_movement_smoke_settings_v1.json. Each DDQN arm still
  expects480 transitions and27 updates, no evaluation updates.
- Native PPO class agent/ppo.py and model/trainer settings from
  configs/tsc/b22_confirm_ppo_s1121.yml, widths128/128, existing1024 rollout and
  native update cadence. Do not shrink PPO's rollout to force a smoke update.
  At300s PPO can have zero updates; separate software fixture must fill1024
  synthetic transitions and test the actual existing optimizer/GAE path.
  Do not call that a traffic training result.
- Native MP uses agent/maxpressure.py and t_min from
  configs/tsc/b22_maxpressure_screen_s1111.yml, preserving tie/min-green behavior.
- Neutral N-MPC uses unchanged network_predictive_control_recovery1.py, planner
  settings from h24 settings_recovery1.json, snapshot(behavior=false); neutral
  constants2.6s headway/.9s startup retained, not refit or measured parameters.
  This is a fresh comparator adapter, not re-opening the closed H24 experiment.
- No behavior parameter tables are used by either H29 Q model.
- Shared reward: existing Scheme A, disabled shaping/bonus; collect every tick
  and average20 native float rewards for each node. Verify independently against
  raw queue/count components on every tick. PPO native reward_scale remains1.
- Common evaluation: per-tick incoming stopped(speed<0.1) queue, native road-mean
  dimensionless speed-loss delay, arrived-only actual travel time and throughput.
  Historical detector queue stays only in the unchanged native reward. No reward
  ranking or old historical-queue percentages reused as stopped-queue results.
- Maximum2workers, unique per-run output/log/status, source/config/dependency
  hashes frozen BEFORE live launch. Each child timeout900s. No silent restart;
  preserve engineering failure and diagnose locally.

## Gates and Progression

Before live launch: software tests must verify accumulator equals native20-tick
mean and differs from endpoint on a varying fixture; scalar/shape/finiteness
validation; existing PPO update code executes with1024 synthetic samples; native
MP action equality to its actual method; neutral planner adapter no style inputs;
causal H29 feature tests and34 earlier tests remain passed. Whole source/hash
read-only audit must prohibit route setters/vehicle speed setters/future demand.

Live PASS:5/5 completed, all16/4 phases and timing preserved, exact registered
simulation budgets, all reward/metric arithmetic correct, no collision/teleport/
phase/route/type mismatch, no harmful exceptions, frozen evaluation weights,
H29 true updates and same initial Q/capacity, >=95% current first-TLS intent
availability and>=90% known privileged synthetic labels. Do not rank this smoke.
No200ep or50ep screening authorized by this preflight.

If PASS: separately freeze bounded50ep paired backbone/behavior screening with
new unused seeds, same learned-method environment budget, native PPO settings,
stateless baselines evaluated identically, endpoint checkpoint only, fresh
confirmation/formal seeds, safety/travel-time/throughput and advancement gates.
No repeated architecture or heldout tuning; final dual10% remains independent
formal acceptance, not a target forced in this preflight.
If FAIL: stop before screening and preserve evidence; distinguish engineering
compatibility failure from method performance. No blanket retry or threshold edit.
