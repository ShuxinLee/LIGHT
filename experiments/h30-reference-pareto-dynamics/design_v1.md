# H30: Reference-Pareto Dynamics Predictive Control

Date: 2026-10-06 (Asia/Hong_Kong). Status: new bounded hypothesis,
software prototype only; no simulator performance result.

## Problem and change of mechanism

H29E is CLOSED. Its safe external reference in that screen was neutral N-MPC.
APC versus that reference improved paired queue by11.889489% but worsened the
dimensionless delay proxy by10.662194%. BH had two adverse observed queue
increments, a missing third test, and safety failures. These observations
motivate a change, but do not identify their physical cause.

Do not continue the H24-H28 service parameter or H29 direct phase-Q branch.
The new hypothesis is: supervised prediction of the paired, action-dependent
traffic response, combined with refusal of predicted queue/delay tradeoffs,
can improve a competent reference policy. Style information is retained only
if it improves that prediction and then control relative to the identical
no-style policy. This is not a new PPO loss, a Q residual, or a fitted headway.

Names: RPD-MPC (no style) and BH-RPD-MPC (style-conditioned response).
The implementation is a receding one-interval model-based policy prototype,
not a complete SUMO controller and not a DRL algorithm. Do not relabel it DRL.

## Reference, observations and actions

1. Start from the original neutral N-MPC joint action a0 at all16 intersections.
   Its constant neutral tables remain comparator settings, not refitted behavior
   parameters and not evidence of physical service-rate identification.
2. Keep native four phase indices,10s decisions,0.5s simulation ticks and3s
   strict yellow execution. The actuator stays outside the new model.
3. Common features use current stopped vehicles, moving demand within the known
   interval, speed/position/acceleration/gaps, current first-TLS intent, actual
   phase clock and observed downstream occupancy. No future departures, route
   continuation, future turn truth or trajectories can enter the policy.
4. Behavioral inputs, when lawfully available, describe the *currently observed*
   vehicle styles of the candidate-served versus reference-served traffic.
   Existing synthetic vType labels are PRIVILEGED_CONTROLLED_INPUT, not field
   behavior recognition. Intersection/grid proportions cannot invent labels.
   Incomplete attribution uses the exact frozen no-style model instead.

## Small nested action-response model

For joint candidate a, predict paired interval-average differences:

\[
\Delta y(a)=\left[Q(a)-Q(a_0),D(a)-D(a_0),C_A(a)-C_A(a_0)\right].
\]

Q is the actual stopped count with speed<0.1m/s, averaged over incoming lanes
according to the common harness. D is the unchanged dimensionless speed-loss
proxy, not seconds per vehicle. C_A is minus the original SchemeA reward,
using the same per-tick signal and20tick average. No shaped reward is added.

The common model has twelve causal feature columns plus intercept. Fit once
with ridge lambda1.0 on fresh registered training data. Freeze these39 scalar
coefficients. The behavior block fits six columns against the *remaining*
paired residual, giving18 additional scalar coefficients:

\[
\widehat{\Delta y}_N=[1,x]^T W_0,\qquad
\widehat{\Delta y}_B=\widehat{\Delta y}_N+z^T W_B.
\]

W0 is byte-identical between arms. Neutral allocates the same57 coefficient
slots with WB=0; BH alone fits the18 optional coefficients. Nominal storage
matching is NOT equal effective statistical capacity. Therefore a prospectively
fixed label-permutation model with the same18 fitted slots is mandatory before
attributing improvement to actual styles. No neural network, graph attention,
confidence gate, startup/headway table or PPO-logit correction is introduced.

Freeze input scales from physical/current-state quantities before data. The
current prototype takes already-built vectors; it does NOT implement their live
SUMO extraction. Final field schema must be audited before any data collection.

## Paired error and action choice

Use a separate calibration seed to compute the90th percentile, with order
statistic ceil(0.9*n), of absolute paired prediction error for each output.
Calibration radius e is frozen; holdout labels do not change it. These are
empirical error envelopes, not calibrated conditional safety certificates.

Candidate upper paired response is U(a)=predicted_delta(a)+e. A candidate is
eligible only when its state/action support has been independently verified,
its finite-storage feasibility has been independently checked, UQ<0, UD<0,
and UC<=0. Reject invalid phase vectors before scoring. Among eligible joint
candidates minimize UC, then UD, then UQ, then joint-action lexicographic order.
There is no adjustable queue/delay weighting and no ten-percent objective.
Otherwise return a0 unchanged. The baseline vector always remains available;
the prototype cannot certify even the reference's physical safety.

Receding search is bounded to two deterministic coordinate sweeps over all16
nodes and four native actions: at most129 joint proposals per decision. Later
nodes see earlier accepted changes, but *every* proposal is checked against
the same original joint reference and network-wide response. No sum of
independently accepted local changes may bypass the final joint guard.
The present selector evaluates supplied joint candidates; this search driver
and live response predictor are not yet integrated.

## Why this may address the observed failure

The gate explicitly refuses predicted queue-for-delay exchanges, the central
negative pattern in H29E. It does not guarantee simultaneous measured gains.
Model errors, restrictive error bounds or lack of off-reference coverage can
make it useless or unsafe. All are registered reasons to terminate H30.
BH can help only if styles predict residual, action-dependent traffic response
after common physical features are already supplied. A null or adverse style
result closes BH, not a reason to add more modules.

## Execution boundary

This design authorizes source-only implementation and tests, not traffic.
Before fresh replay smoke, separately freeze concrete harness/config/hash,
cache/clock/RNG snapshot equivalence, seeds and output paths. Offline paired
SUMO branches may generate labels under fixed departures; they must never be
queried online as an oracle or used as deployment features. Cached world
detectors and random state must be faithfully restored, not assumed restored.
See protocol_architecture_v1.md and validation_plan_v1.md.

Final acceptance still requires independent formal queue and delay improvements
>=10% against the strongest safety-qualified same-budget comparator, additional
BH improvement versus matched RPD, zero safety violations, TT/throughput costs
and uncertainty audit. Neither this design nor passing fixtures establishes it.
