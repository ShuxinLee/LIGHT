# H25 preregistration: causal queue-prefix behavior service

Registered2026-10-04 before implementation/simulation. Latest human instruction
authorizes a new behavior-module design. H24 v1 stays failed and closed; its
selection seeds1601-1603 and the final reserve1701-1705 must not be used here.

## Question and fixed change

H24 behavior service averages all stopped styles and holds those averages fixed
over30s. It ignores front-to-back composition changes during discharge and the
styles of current moving arrivals. Hypothesis: preserving queue-prefix order and
propagating observed style mass through the same network improves next10s service
prediction and can then improve control over the unchanged neutral N-MPC.

New working name: Prefix-BH-NMPC. Ordered stopped vehicle cohorts have measured
headways. Only the front cohort supplies current headway. A new green episode
uses the queue leader's startup loss, not the whole-queue average. Discharged
fractional style mass is removed from the queue front and propagated with the
existing lane-link turn-share approximation. Current moving vehicles join the
virtual queue at the same current-speed/position ETA as H24, carrying their own
observed synthetic style. Future uninserted demand and future route paths are not
read. Incoming propagated style mass is ordered by modeled arrival time.

This is not a new routing model: movement splits, topology, storage, link delays,
planner, objective, detector/history projection and actual actions are unchanged.
Within-step fluid mixtures and lane changes remain approximations. No pair-type
headways, learned coefficient or additional feature is allowed in v1.

Physical setting is the existing spatially heterogeneous route, demand1.0, all16
intersections,0.5s SUMO ticks,10s decisions,3s strict yellow,1s model ticks and30s
horizon, one coordinate sweep. H22 mechanism medians fixed at headway3.0/2.6/2.4s,
startup1.0/0.9/0.8s. No fitting, reward/action/route/vehicle changes or PPO updates.
Perfect synthetic style access is explicitly an upper-information assumption.

## Engineering stage

- Unit tests: ordered consumption, mass conservation, downstream capacity, typed
  arrivals, no future mass, startup leader, unknown neutral fallback and exactly
  identical original neutral rollout/actions when all cohorts are neutral.
- Smoke: engineering seed1610,300s,neutral_nmpc and prefix_behavior_nmpc,2 runs.
  All16 legal actions, unchanged hashes/reward/boundaries, no policy updates,
  finite metrics, matched initial state, zero collisions, candidate no extra
  teleport relative to neutral. No efficacy selection using this engineering seed.
- Add read-only current stopped-vehicle instrumentation speed<0.1m/s on incoming
  lanes, independently compare to SUMO halting counts. Legacy waiting-history
  proxy remains separate; current dimensionless delay evaluator is unchanged.

## Prediction-relevance gate, before candidate control screen

Fresh seeds1611/1612,1800s each,only the frozen neutral controller acts. New module
is a shadow predictor and cannot change actions. At every10s boundary, forecast
the next10s queue and confirmed stop-line departures under the actual chosen
joint action, held for that interval. Keep every raw tick-crossing record,
prediction and missing/teleport/lane-change exclusion.

Eligible service lane-intervals: controlled incoming lane, initial stopped queue
>=3 and its chosen phase serves an existing movement. Require>=100 eligible
lane-intervals and>=8 intersection owners per seed. Actual departure is a direct
incoming-to-connected via/outgoing lane transition, excluding teleports and
unconnected lane changes. Future simulation observations are labels only.

Promotion requires prefix vs identical neutral shadow predictor aggregate service
MAE reduction>=5%, service MAE not worse on either seed, and initial-nonempty-lane
next-step physical-queue MAE not worse on aggregate. All engineering gates pass.
No model fitting or tuning after reading these seeds. Failure closes this v1.

## Control screen, conditional authorization only

Only prediction PASS plus independent arithmetic/hash audit authorizes fresh
seeds1621-1623,neutral_nmpc vs prefix_behavior_nmpc,1800s each,6 runs. Primary
queue is explicitly physical stopped count per intersection (not H24 proxy);
primary delay is the unchanged dimensionless incoming-road speed-loss evaluator.
Old H24 numbers must not be compared as though their queue definition matched.

Promotion: both physical queue and delay aggregate gains>=2%,both improve on>=2/3
paired seeds,no extra collisions/teleports on any seed,aggregate throughput loss
<=2% and travel-time increase<=2%. Legacy queue proxy is secondary only. Gate
failure closes v1 with all seeds/logs retained. No10% claim or training follows
automatically. Strongest safety-qualified baseline remains unresolved and later
formal tests need separate registration and fresh untouched seeds.

## Budget and recovery

Two workers maximum,1800 wall seconds/run,finite stages and no parameter sweep.
Locks, unique output/log paths, atomic status,skip COMPLETED; audit stale/failed
before any recovery. Only evidenced engineering fixes in a separately registered
version may be recovered. No deleted logs/seeds, relaxed gates or efficacy tuning.

No final optimality/top-journal guarantee, Word or manuscript generation.
