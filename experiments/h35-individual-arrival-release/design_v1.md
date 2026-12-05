# H35: individual behavior-conditioned arrival and release prediction

Human authorization, 2026-10-12: implement the proposed behavior -> arrival/start/
release prediction -> signal decision chain and test whether road efficiency improves.
The human supplied the mechanism; model choice and numerical gates below are AI
proposals registered before fresh traffic. No promise of improvement or optimality.

## Mechanism and minimum implementation

An individual driver's label alone does not determine an arrival time. Current
position, speed, acceleration, leader gap/speed, current queue, intended next TLS,
receiver occupancy and the committed signal plan also matter. Fit a small proven
supervised estimator first, not another untrained PPO controller/governor.

At every native 10s decision, record currently visible incoming vehicles within
200m of their lane stopline. Freeze physical inputs BEFORE advancing the engine.
The original controller's next four-phase action vector is committed for10s.
Record three events within that fixed causal window:

1. Near-stopline arrival: first observation at <=20m on the current incoming edge;
   eligible only if current distance>20m. This is not intersection crossing.
2. Release: actual incoming-to-via crossing of the originally intended movement.
   Lane/turn realization changes remain explicit zero/nonrealization outcomes,
   not silently discarded. Current firstTLS intent is not a future turn oracle.
3. Start: initially stopped(speed<0.1m/s) vehicle first reaches>=0.5m/s; eligible
   only if initially stopped. No style-specific startup constant is assumed.

Event-free windows have indicator0 and restricted time10s, not a fabricated
uncensored ETA. Every eligible initial vehicle is retained; no selection by
future green end, successful crossing or observed future arrival. Time labels
and indicator labels are paired so censored time10s is never called true arrival.
Queue/cohort forecasts concern the CURRENT observable fleet only, not vehicles
departing later or unseen future upstream demand. Full network coordination and
longer horizon downstream ETA remain a later registered stage, not results here.

Physical predictor, behavior predictor and same-capacity current-label permutation
use the same model settings and physical inputs. Style is a three-coordinate
one-hot block, absent in physical arm. Missing labels preserve zero block and
explicit exact prediction fallback to the physical arm. Behavioral vTypes are
privileged controlled synthetic labels, not real driver identification or
calibration. Existing grid-time class shares cannot fabricate individual labels.

## Why this differs from the closed attempts

No H33/H34 deadline governor or untrained greedy controller executes. A native
stateless MaxPressure collector supplies fresh continuous observations. No
teacher cloning, startup/headway table fit, Q-value oracle, model snapshot replay,
neural attention, confidence gate or PPO residual is introduced. The common
controller is fixed during predictive evaluation, avoiding attribution of a
new backbone or governor to behavior. H24-H34/B24-B28 remain closed/unmodified.

## Prospective chain

A source fixtures + independent formula review -> B fresh300s collection smoke ->
C fresh train/calibration + frozen fit -> D fresh heldout predictive gate ->
E SEPARATELY REGISTERED same-controller physical/behavior/permutation closed loop
and strongest safe matched-budget baseline comparison. E is not yet authorized.
Prediction PASS is not control benefit. Final independent dual10% remains a
separate acceptance test and is not forced by this design.

## Safety and scope

All16 intersections, original4green phase definitions/3s strict yellow, fixed
OD/departure plan/route paths/vTypes/demand1.0/native SchemeA reward. Native
MaxPressure t_min10s; no vehicle path/speed control, future departure reads as
features or future route continuation. Actual routes are read only in isolated
audit guards. Baseline safety must be observed, not assumed from its name.
Any collision/teleport/illegal/short-yellow/route/type/unknown intent stops the
run with offending tick retained. Unsafe collector does not refute behavior
prediction, but cannot qualify an efficiency comparison. Keep all missing,
partial windows, failures and unfinished vehicle accounting.

## Grounded sources and limits

- Xie, Smith and Barlow (2012), Schedule-Driven Coordination for Real-Time Traffic
  Network Control. https://ojs.aaai.org/index.php/ICAPS/article/view/13510
  Supports arrival/schedule/network coordination as an existing approach, NOT
  this predictor's novelty or efficacy. No borrowed performance percentage.
- SUMO vehicle definitions: https://sumo.dlr.de/docs/Definition_of_Vehicles,_Vehicle_Types,_and_Routes.html
  accel/decel/headway/startupDelay have distinct meanings. Existing three vTypes
  specify different acceleration/speed/headway, no explicit startupDelay. Do not
  modify these types to manufacture a behavior effect.
- SUMO following-model documentation: https://sumo.dlr.de/docs/Car-Following-Models.html
  tau is desired headway, not measured startup reaction time. Predictions must be
  tested against fresh actual events; signed native delay is NOT seconds/car.
