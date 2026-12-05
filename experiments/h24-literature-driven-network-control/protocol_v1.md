# H24 preregistration v1

Frozen before any H24 simulation on 2026-10-04. User authorization: redesign from
recent original journal/conference methods, beyond the previous PPO modules.
This reopens a new bounded question; it does not reopen B24-B28 or H23.

## Falsifiable question

Can a mass-conserving all-intersection rollout translate measured type-dependent
discharge service into better network phase decisions than the **same** rollout
using neutral service? Comparison with MaxPressure tests the backbone separately.
H23's static score correction cannot answer this question.

## Frozen design

- Existing repaired S4 Changsha 4x4 network, 16 controlled intersections.
- Existing spatially_heterogeneous route/vType file, scale 1.0. Hashes frozen at
  preparation. OD, requested departures, vehicle IDs/types and route edges intact.
- SUMO tick 0.5 s, action every 20 ticks = 10 physical seconds, strict yellow 3 s.
  This matches B22, rather than confusing ticks with physical seconds.
- Horizon 3 existing decision intervals = 30 s; model tick 1 s.
- Queue/occupancy conservation, delayed inter-link arrivals and finite receiving
  storage. Initial moving arrivals use current speed/position only. No future
  demand file or future observed trajectory may be used by the controller.
- Current next-signal movement may be read to estimate legal lane-link split;
  behavior is not a routing probability. Empty/unknown split uses legal uniform
  split, transparently marked as an approximation.
- Headway/startup in seconds from H22 mechanism seeds 1401/1402, not held-out H22
  seed 1403: calm 3.0/1.0, neutral 2.6/0.9, aggressive 2.4/0.8. Unknown types
  fall back to neutral. These are controlled synthetic measurements, not field
  calibrated parameters or a validated model at a new time resolution.
- Model storage uses neutral vehicle length plus gap (7.5 m) for **all** methods;
  this is a planning approximation, not a modification of SUMO road capacity.
- Coordinate descent: deterministic phase-pressure initialization, one sweep
  through 3 time slots and all 16 intersections. Incumbent wins numerical ties.
  Not an exact/global joint optimizer; no coefficient/window/solver sweep.
- Objective is the existing scheme_a negative reward predicted at decision
  boundaries, not a new queue/delay-weighted reward: mean incoming-road lane queue
  plus absolute intersection count pressure divided by incoming+outgoing lanes,
  clipped at 200. No extra stay bonus, auxiliary reward, or behavior reward.
- Behavior-neutral and behavior-conditioned methods have identical inputs apart
  from current stopped-vehicle style proportions in service calculation.
- Current vType access is perfect synthetic style identification. It is an
  experimental upper-information setting, not real-world sensor availability.

## Methods and budget

1. `maxpressure`: existing native MaxPressure, unchanged.
2. `neutral_nmpc`: identical new network model, all service neutral.
3. `behavior_nmpc`: new network model with type-dependent service.

No model fitting or policy updates in this protocol. Native PPO may be used as a
reward/metric compatibility shell only; its sampled/logit action is never used.
All three methods use exactly the existing phase index set.

### Stage A: tests and engineering smoke

Seed 1600 only, 600 physical seconds per method (3 runs). No efficacy selection
from this seed. Must pass finite metrics, 16 intersections, legal actions,
matching physical timing, no optimizer steps, frozen input/reward/core hashes,
runtime signal-only flags, no harmful exceptions and zero collisions. Candidate
teleport starts must not exceed the native MaxPressure smoke. The model must pass
mass-conservation, shared downstream capacity, duplicate-lane, phase indexing,
startup, no-behavior equivalence and joint planning tests.

### Stage B: bounded exploratory paired screen

Authorized only after Stage A passes. Fresh seeds 1601,1602,1603; all methods,
1800 physical seconds each (9 runs). No rerunning a completed pair, no dropping
failed seeds. Resource maximum 2 workers; no automatic increase. Per-run ceiling
90 wall minutes. Output/log/controller locks and frozen hash checks required.

Paired seed analysis with the established common evaluator:
- queue = stopped vehicles on incoming lanes summed per intersection;
- delay = dimensionless incoming-road mean lane speed loss, NOT seconds/vehicle;
- final travel time and throughput descriptive guardrails, no reward ranking.

Promotion requires BH-NMPC vs neutral N-MPC **both** queue and delay mean gain
>=2%, improvement in both metrics on at least 2/3 seeds, no extra collisions or
teleport starts on any paired seed, throughput loss <=2% and travel-time increase
<=2% on the aggregate. BH-NMPC must also not worsen either primary metric vs MP.
Any method/coverage/safety failure closes v1; engineering failures may receive a
separately recorded, evidence-based local recovery without parameter tuning.

Stage B is model/method screening, not final independence or the 10% claim.
No guarantee of improvement is made. All arithmetic must be independently
recomputed from retained per-decision records before any promotion.

## Later stage, not authorized by this document

Reserve seeds 1701-1705 for a separately registered full 3600s validation only if
Stage B passes. Do not run, inspect or tune on them now. Final baseline audit must
include a safety-qualified strong PPO controller and competitive rule/value
baselines on the same scenario and common evaluator; baseline strength is still
unresolved. Both queue and dimensionless delay must improve >=10% against the
qualified strongest baseline with safety/travel-time/throughput audits and paired
uncertainty. A new DRL learner/distillation is a separate hypothesis, not automatic.

Retired seeds 841-843,907-909,1311-1313,1501-1503 remain retired. No Word or paper
generation. No assertion of global optimality or journal acceptance.
