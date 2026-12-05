# S1 signal-execution and simulation-safety protocol v1

Recorded on 2026-09-06 before implementing the opt-in strict transition path or
running S1 trajectories. This is an AI-selected diagnostic protocol. It does not
authorize PPO training, algorithm ranking, or comparison with old environment
results.

## Trigger and question

The completed H18 common-heldout collection reported large per-step sums of
collision-involved vehicles and teleport starts. A read-only unit characterization
of the existing `Intersection.pseudo_step` found that, once its timer exceeds the
yellow duration, a changed requested phase is sent directly to `_change_phase`
without `prep_phase`. The aggressive controlled profile also has tau=0.8 s while
the current simulation step is 1.0 s. SUMO documents tau below simulation step as
a collision risk. Neither observation alone proves the cause of all events.

S1 asks which combination of signal transition execution and simulator time step
removes collision events while preserving fixed demand, routes, vehicle profiles,
decision time, action identities and the signal-only boundary.

## Frozen factors and traces

Four conditions:

1. `legacy_step1p0`: unchanged legacy phase executor, 1.0 s step.
2. `strict_step1p0`: opt-in strict yellow state machine, 1.0 s step.
3. `legacy_step0p5`: unchanged legacy transition logic, 0.5 s step.
4. `strict_step0p5`: opt-in strict yellow state machine, 0.5 s step.

Diagnostic seeds: 421, 422, 423. Each condition/seed runs 3600 physical seconds.
At every 10 physical seconds, a behavior-blind uniform categorical action is drawn
for each of 16 intersections from a private seed-controlled RNG. The entire action
schedule is generated before SUMO is queried and is identical across the four
conditions for a seed. A 0.5 s run therefore executes 20 simulator steps per
decision; a 1.0 s run executes 10. No policy is trained.

The strict state machine uses exactly 3.0 physical seconds of generated yellow
before the requested green. It is opt-in; legacy behavior remains default. A
request arriving during yellow does not replace the target because the registered
schedule holds each request for 10 s. Direct green-to-different-green transition
is forbidden in strict mode. The engine's phase index and red-yellow-green string
are recorded at every simulator step.

## Fixed inputs and boundaries

- Network: `changsha4x4_behavior_spatially_heterogeneous`.
- Demand scale 1.0; unchanged 9310 scheduled departures, OD, departure times and
  route edge sequences.
- Unchanged controlled synthetic calm/neutral/aggressive vType file and values.
  This protocol does not relabel them as measured calibration.
- Existing four phase-action identities, 10 s physical decision interval and
  signal-only actions.
- No rerouting, guidance, dynamic assignment, behavior reward, EMV injection or
  action override.
- Original route, roadnet, vType/profile, reward and algorithm files are not edited.
- Any environment repair creates a new version. Old and repaired results are not
  paired or pooled for algorithm ranking.

Frozen preimplementation SHA-256 of `world/world_sumo.py`:
`85C5F2E109D17C6F0BD398F9FFA6E363CA47FDFBEFECDBA12BDD7200DDBEA476`.

## Measurements

For each trajectory record:

- effective SUMO seed, step length, scale and loaded vType parameters;
- requested action, engine phase index/state and transition type per intersection;
- direct green-to-different-green violations;
- yellow run durations and completed green changes;
- collision event-step count, summed collision-involved count, and unique IDs;
- teleport-start event-step count, summed count, unique IDs, and same-step overlap
  with colliding IDs;
- departures, arrivals and pending vehicles at 3600 s;
- input, implementation, action schedule and output hashes.

Counts, unique IDs and event steps are distinct quantities. No summed count is
reported as a crash count or percentage of unique drivers.

## Frozen checks and interpretation

Data are valid only if all 12 trajectories finish, simulator seeds and physical
durations match, action schedules match across factors, strict mode has zero direct
green-to-different-green violations, vType/input hashes match, and signal-only
boundaries hold.

Primary safety requirement for a candidate repaired condition:

1. zero unique colliding vehicle IDs and zero collision event steps in each of
   three seeds;
2. zero direct green-to-different-green violations in each strict run;
3. no nonfinite state, simulator error or route/input mismatch.

Teleport is a separate operational validity check. Report its unique-ID fraction
relative to departed vehicles and pending vehicles. A condition with any teleport
is not automatically called physically invalid because SUMO teleport can be a jam
removal rather than a collision consequence; however, no performance baseline is
authorized until a subsequent trained/control-representative smoke documents the
reason and brings unique teleport fraction below 1% in each seed. S1's random
controller is diagnostic and may be congested.

Factor attribution is descriptive at n=3. Report paired seed changes for strict
versus legacy at each step and 0.5 versus 1.0 within each executor. No statistical
significance, traffic-performance gain, 10% improvement or optimality claim.

## Consequences

- If `strict_step0p5` meets the primary collision requirement, freeze it as the
  candidate safety environment and next run a separately registered matched PPO
  smoke with direct engine/event logging. Do not reuse old PPO metrics.
- If strict 1.0 s also has zero collisions, prefer 1.0 s provisionally because it
  changes fewer numerical assumptions, but still verify tau/step validity and
  teleport under a trained policy before formal use.
- If neither strict condition meets zero-collision requirements, stop control
  training and diagnose network connections, phase strings, vehicle dynamics and
  collision objects. Do not tune an RL model around an unsafe simulator.
- Legacy conditions are diagnostic controls only and cannot be selected because
  they score better on traffic metrics.

Implementation status at registration: strict transition path NOT_IMPLEMENTED;
runner NOT_IMPLEMENTED; S1 trajectories NOT_RUN; no S1 outcome exists.
