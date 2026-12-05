# H37: Current individual-response temporal exclusion

Authorization: human 2026-10-13 continue, under the human mechanism individual
response -> arrival/start/release timing -> signal efficiency. This specific
bound and gate are AI hypotheses, not previously established results.

## Failure-informed change

H35/H36 found zero incremental categorical-label prediction gain in their
registered HGB scopes. They remain closed; none of their data is fitted,
rescored or used to select H37. H37 does not add a learned network, fit a service
table, equate tau with reaction time, or estimate exact ETA from a class label.

The new question is whether the current driver's acceleration ceiling can
exclude arrival before the NEXT native 10 s decision, more often than a common
source-maximum acceleration ceiling. This is a one-sided reachability bound:
possible arrival is NOT predicted passage. A no-protected-discharge certificate
under a held native green is NOT permission to switch or a safety certificate.

## Source-supported arithmetic

Pinned installed SUMO 1.19.0 source, MSCFModel::maxNextSpeed, limits next speed
by current speed plus configured acceleration times the simulation step and
type maximum speed. Krauss and lane-changing adaptations use that bound.
Reference source:
https://github.com/eclipse-sumo/sumo/blob/v1_19_0/src/microsim/cfmodels/MSCFModel.cpp
https://github.com/eclipse-sumo/sumo/blob/v1_19_0/src/microsim/cfmodels/MSCFModel_Krauss.cpp

For h=10 s, dt=0.5 s, use 20 semi-implicit steps:
v[j+1]=min(max(v[0], Vmax), v[j]+a*dt), D=sum(v[j+1]*dt).
A vehicle is excluded only if its current front-to-stop-line distance > D.
All comparisons are conservative, with 1e-7 m numerical tolerance.
Physical arm uses source maxima a=3 m/s^2, Vmax=25 m/s. Individual arm uses
read-only CURRENT getAccel and getMaxSpeed, falling back exactly to physical
when missing. Permutation shuffles complete current (a,Vmax) tuples within
node/current-lane-speed-limit groups, retaining missing positions and multiset.
Same functional capacity; no fitted coefficients or threshold tuning.

SpeedFactor and AllowedSpeed are logged for interpretation only, NOT used as
strict caps: desired lane speed is not a proved hard upper bound in every
model condition. Actual per-vehicle speedFactor may differ within a vType;
this is separately checked, not assumed to deliver value.

## Causal and spatial scope

Use every CURRENT vehicle on every mapped incoming edge, not just vehicles
whose current intention matches green. A vehicle is included in each phase
having an uppercase-G connection from its edge. This conservative edge union
does not assume a future realized turn. Permissive-only movements remain
logged and in queue/delay; they are not represented as direct protected levers.

An eligible window starts before action application, with no yellow and a
known native FixedTime action equal to current green. All such windows are
retained, including empty/trivial certificates. Discharge labels use actual
incoming->internal-via crossings; disappearance is not passage. Direct receiver
crossings require the preceding current intention. Unknown crossings fail.

Source geometry guard: all incoming lanes per edge have equal length/speed;
minimum length must exceed source Vmax*(10+0.5). No custom departPos/Speed or
per-vehicle speedFactor overrides, no stops/flows/custom CF model, and no
ballistic update option. New incoming vehicles cannot traverse a full edge in
the interval under the guarded source assumptions. Live entry position, speed,
acceleration and initial-cohort crossing coverage are independently audited.
Do not inspect future loaded vehicles or route continuation for features.

## Bounded stages (traffic not authorized by this source document)

A: pure software/source audit. All fixtures, independent arithmetic, immutable
source hashes and prior frozen evidence must pass before registering traffic.
B: separately registered fresh seed37100, 300 s shadow-only smoke, 600 ticks,
one CPU worker. Zero fit/updates/changed signal actions. Full raw audit must
pass, including zero native safety violations, acceleration-bound violations,
false physical/individual certificates, missed-cohort protected crossings and
phase/route/type errors. Smoke opportunity counts are descriptive only.
C: only after B, separately register fresh37101/37102, each1800s, same settings,
max2workers. These are fresh validation, not training/calibration datasets.
Require both seeds: zero false individual certificates, >=10 additional correct
individual-vs-physical eligible-window certificates, >=4 represented nodes,
and individual additional correct certificates > permutation additional correct
certificates. Otherwise FAIL/INSUFFICIENT_ACTION_LEVERAGE and close this ONE
candidate without tuning or collecting extra seeds. Report denominators and
overlapping-window dependence. No confidence claim from raw row count.
PASS allows ONLY a new preregistered action-value experiment, not direct PPO,
closed-loop deployment, 50/200ep or formal evaluation.

## Unchanged research boundary

All16 original four signal actions; fixed OD/departures/route/vTypes/demand;
native SchemeA reward per tick and float32 20-tick average. Mean16 incoming
stopped SUM(speed<.1), original signed dimensionless speed-loss delay (not s/car),
negative values retained. No vehicle/path/speed control, simulator oracle,
future demand, teacher, save/load or old heldout fitting. Controlled numeric
driver parameters are PRIVILEGED_CONTROLLED_INPUT, not real measured drivers.
Collision/teleport/illegal/short-yellow/route/type changes fail; preserve all
raw records, unfinished trips and engineering/method failures. No repeat of
closed H24-H36/B24-B28. Final independent dual10% remains unestablished.
