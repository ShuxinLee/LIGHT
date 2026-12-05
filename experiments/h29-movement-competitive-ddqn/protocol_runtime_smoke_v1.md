# H29B Runtime Integration and Paired Update Smoke

Registered before live simulator integration or traffic observations, 2026-10-04.
This protocol authorizes engineering smoke only, not screening or 200ep training.

## Repository Scan and Edit Scope

- Tree: agent/, world/, trainer/, generator/, configs/{tsc,sim}/,
  utils/traffic/, scripts/, tests/, experiments/, outputs/.
- Signal entries: run.py, trainer/tsc_trainer.py, world/world_sumo.py and
  Intersection.pseudo_step; H29 uses a separate runner and the unchanged World.
- Legacy non-signal entries: EMVroute/, World._emv_routing_tick,
  World._init_emergency_vehicle_config. Existing only-signal flags bypass these.
- No training process is active. Existing baseline command is run.py with the
  b22_confirm_ppo_s1121 YAML/SUMO configuration; it is not relaunched here.
- Configuration: native world flags in YAML; sim JSON references a SUMO XML file.
  New H29 settings and per-run generated JSON/XML stay in the H29 output tree.
- New files: causal movement features, PFRL learner wrapper, isolated smoke
  runner, independent audit and focused tests. Modified: research tracking only.
- Unmodified: agent/, world/, trainer/, generator/, original route/net/vTypes,
  reward/action definitions and every previous branch's evidence.
- Risks: native four-phase mapping vs example eight-phase maps; duplicating
  lane demand over turns; confusing historical detector queue with stopped
  queue; privileged synthetic labels; replay time units and shared batch reset.

## Hypothesis and Frozen Budget

Can the frozen 2222-parameter MovementCompetitionQ architecture execute and
actually learn through PFRL DoubleDQN on all 16 real intersections while preserving
the exact native action/reward/environment contract? No performance hypothesis
is tested by this short engineering run.

- Arms: APC-DDQN (use_behavior=false) and BH-APC-DDQN (true).
- Fresh engineering seed: 1810, same in both arms. Not a selection or formal seed.
- Each arm: one 300s training episode plus one 300s deterministic greedy evaluation.
- SUMO step 0.5s, existing control interval 20 ticks (10s), strict yellow 3s.
- Same repaired Changsha net and spatially_heterogeneous route/vTypes as B22;
  demand_scale=1.0. No file alteration or synthetic-label reassignment.
- Exactly 4 existing actions per intersection; shared model across 16 nodes.
- Same model initialization seed, capacity, pooled kinematics and receiving-lane
  features; behavior columns initialized zero. Initial Q and tensor states must
  agree exactly. Neutral disables only class-conditioned inputs.
- Adam lr=0.001, gamma=0.99, replay capacity=10000, minibatch=32,
  replay_start_size=64, update_interval=16 transitions (one joint decision),
  target_update_interval=256 transitions, max_grad_norm=5, Huber TD loss.
- Linear epsilon 1.0 -> 0.1 over 480 per-node transitions (30 joint decisions).
  Reset=true, terminal=false at fixed-horizon truncation; all 16 replay env_ids
  remain separate. Evaluation performs no updates. CPU, torch threads=1.
- Expected training transitions 480, optimizer steps 27, evaluation transitions 0.
- Maximum two independent processes; no tuning or escalation within this batch.
- Each child timeout 600 wall seconds. Save all logs and failures; no automatic
  retry of failed/stale runs. Controller flock and per-run atomic claim.

## Feature and Metric Semantics

Use the ten pooled and fifteen optional behavior features in design_v1.md.
Current next-TLS/link index identifies a movement, never a future route sequence.
If a current link is known but outside the controllable movement union, exclude
and report it. If attribution is unavailable, split mass equally only over
topology-compatible movements of that lane and mark fallback. Never duplicate
one lane's whole demand over each turn. Weighted mass is conserved.

Speed/limit is averaged; normalized acceleration is clip(mean(accel)/3,-1,1);
normalized valid same-lane leader gap is clip(mean(gap)/50,0,1). Class-centered
statistics use the same operations and subtract pooled statistics. Missing class
or no valid gap within a class gives centered zero, never an invented gap. Labels
behavior_calm/neutral/aggressive are PRIVILEGED_SYNTHETIC_CONTROLLED_INPUT;
unknown labels remain unknown, and no grid proportion is converted to a label.
Missing labels => all-zero behavior block, controller remains usable.

Reward is existing CustomRewardGenerator scheme_a with behavior reward disabled:
clip(-road-mean historical detector queue - abs(native pressure)/lane count,
-200,200). Independently reconstruct from raw native inputs on every decision.
Reward is not the physical queue evaluation statistic.

Evaluation uses sum of current incoming stopped vehicles (speed<0.1) per node,
and native road-mean dimensionless speed-loss delay. Compare halting counts to
explicit vehicle-speed counts each tick. Store tick observations separately
from learning inputs. Travel time is arrived-only actual departure-to-arrival;
throughput is arrived count. These 300s numbers are not control-benefit evidence.

## Gates, Evidence and Progression

Freeze source/config/net/route/protocol/library hashes before launching a child.
Initial topology must match live controlled links and green states in native
order for all 16 nodes. All 4 phases must remain legal without new phase states.
Raw decision records preserve timestamps, assignment/fallback/exclusions,
kinematics, masks, behavior features, Q values, actions and reward inputs.

PASS requires: 2/2 executions complete; finite features/Q/loss/metrics; 480
training transitions and 27 true parameter updates per arm; unchanged evaluation
weights; exactly identical initial model tensors/Q/raw traffic snapshots;
nonzero behavior block present and learned behavior columns change only in
BH arm; all 16 nodes feature-observed; native four-phase audit PASS; per-movement
feature reconstruction and common reward algebra PASS; stopped count agreement;
no illegal action, collision, teleport, route mismatch or short yellow; correct
600s physical budget per arm; all hashes unchanged; no harmful traceback.
Mapping and mass audit reports all missing/unrepresented records. At least 95%
of assigned mass must have exact current-link attribution, and at least 90% of
assigned mass has known labels, for this privileged-input smoke to pass.

Failure retains all seeds/logs and stops progression. A source/config bug may be
locally repaired under a new versioned execution record, not silently overwritten.
Safety failure is not automatically an algorithmic performance failure.
Passing only enables separate preregistration of bounded backbone baseline and
matched behavior ablation screening, with fresh seeds; no screening is authorized
by this document. No re-reading retired heldouts, no formal1701-1705 access.
No global optimum, dual10% result, paper/Word/PDF, or old-branch resurrection.
