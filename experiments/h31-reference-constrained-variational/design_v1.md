# H31: Reference-Constrained Variational Policy Learning

## Authorization and Failure-Driven Pivot

The human explicitly requested another algorithm redesign after H30B closure.
H24-H30 and B24-B28 remain closed. This is a new candidate, not a retry, gate
change, reconstruction of missing endpoints or unpaired replacement for H30.

H29 APC reduced queue but worsened dimensionless delay and failed the zero-
teleport gate. H30 failed engineering identity replay before fitting any model.
Neither result supports more complicated behavior modules. The new hypothesis
is that separating native reward improvement from independent queue and delay
constraints, after reference-policy imitation, is a better learning formulation
than unconstrained action-value maximization.

Names: **R-CVPO** (reference-constrained variational policy optimization) and
**BH-R-CVPO** (the matched behavior-conditioned variant). These are provisional
research names, not validated algorithms or an optimality claim.

## Algorithm

1. Collect fresh uninterrupted reference trajectories using the unchanged
   neutral N-MPC comparator. Record actual transitions, native reward, actual
   stopped queue and dimensionless speed loss. Never save/load a SUMO state,
   query an online counterfactual oracle or inspect future departures.
2. Warm-start a small phase policy by behavioral cloning of reference actions.
   The demonstrator's behavior is not guaranteed to transfer to its approximate
   student. Imitation accuracy and a separate real safety smoke are mandatory.
3. Learn separate reward, queue and delay action-return estimates from real
   transitions. Use expected-next-policy Bellman targets, not Double-DQN max
   targets, headway/startup service tables or PPO-logit residuals.
4. Solve a finite discrete constrained E-step for policy target probabilities.
   Retain the original reward; queue and delay are auxiliary constraints, not
   weights added to a replacement reward. No target is accepted unless the
   independent primal cost/KL checks and numerical dual gap pass.
5. Fit the actor to that distribution in a trust-region M-step. Actor and
   critic trunks are separate: critic updates must not silently move the actor.
   If the E-step abstains, skip the actor update. An eventual runtime delegates
   to the unchanged reference controller, logging every fallback; it must not
   claim that fallback necessarily satisfies the estimated constraints.
6. Validate the actual frozen policy in fresh full trajectories. Estimated
   constraints and KL bounds are not certificates of zero collision/teleport.

## Small Matched Models

Shared across all sixteen intersections and native four phases. Per-phase
common input has ten current physical/history fields. Actor: 10->16->1, ReLU.
Critic: independent 10->16->3, ReLU; outputs native reward return, queue return,
delay return. Each optional behavior branch is a zero-initialized linear map
from three centered style shares to its corresponding outputs, with no bias.
Each arm has 432 nominal parameters. Same initialized common parameters and
zero style maps give exactly equal initial probabilities/values.

The neutral arm disables the style block but has all the same position/speed,
receiver, queue, phase-clock and history information. Equal nominal parameters
are NOT equal effective capacity: a same-capacity label-permutation arm is
mandatory. The paper cannot attribute warm-start/constraints/backbone gains to
behavior. BH must separately beat both neutral and permutation controls.

Common field definitions, to be mapped and audited before live use:

| Field | Causal definition |
| --- | --- |
| stopped_density | Intended served incoming stopped count / static storage |
| incoming_density | Current served incoming count / static storage |
| incoming_speed_ratio | Current mean speed / static lane speed limit |
| receiver_density | Current receiving-lane count / static receiving storage |
| receiver_stopped_density | Current receiving stopped count / static storage |
| moving_fraction | Current served incoming count with speed>=0.1 / count |
| current_approach_distance_ratio | Current mean stop-line distance / lane length |
| normalized_pressure | Current incoming-minus-receiving count / static storage |
| is_current_green | Current native phase indicator |
| current_phase_age | Elapsed native phase clock / fixed60s, capped at1 |

No field is an actual future turning/crossing outcome. A currently observable
first-TLS intention may aid attribution only after runtime source audit.
Style vector per phase is [p_calm-1/3,p_neutral-1/3,p_aggressive-1/3]. Missing
or invalid labels use EXACT ZERO, not fabricated per-vehicle grid labels.
Synthetic vTypes remain privileged controlled inputs, not real inferred labels.
If no reliable labels exist, BH is numerically the corresponding common model.

## Discrete E-Step

For frozen sampled states j with weights w_j summing to one, four-action anchor
probabilities p_j, reward returns R_ja and two cost returns C_jka:

\[
\max_{q_j\in\Delta^4} \sum_j w_j\sum_a q_{ja}R_{ja}
\]
\[
\text{s.t.}\quad \sum_j w_j\sum_a q_{ja}C_{jka}\le b_k\ (k=q,d),
\qquad \sum_j w_j D_{KL}(q_j\Vert p_j)\le\epsilon.
\]

The dual, minimized for eta>0 and lambda>=0, is

\[
g(\eta,\lambda)=\eta\epsilon+\lambda^T b+
\eta\sum_j w_j\log\sum_a p_{ja}\exp((R_{ja}-\lambda^TC_{ja})/\eta).
\]

\[
q_{ja}\propto p_{ja}\exp((R_{ja}-\lambda^TC_{ja})/\eta).
\]

SciPy L-BFGS-B solves the THREE-variable dual; no hand-written numerical core
or simulator query is used. Structural infeasibility is checked by HiGHS LP;
KL/dual failure abstains. Zero anchor support remains zero. Delta=0 retains
the anchor only when its predicted costs meet the bounds.

This is a finite sampled discrete adaptation of CVPO, not the continuous
robotics implementation or a transferred theorem about local traffic safety.
Batch marginal cost constraints do not prove a simultaneous sixteen-node
joint policy is safe; changed state visitation and interference are unresolved
until the registered live and closed-loop gates pass.

## Reference and Reward Boundaries

The reference is neutral N-MPC because it passed the preceding screen's safety
gate, not because global superiority is established. Cost budgets must be
fixed from NEW training-only reference trajectories before learned evaluation.
Native SchemeA reward and mean20tick targets stay byte/arithmetically unchanged.
Queue remains mean16 node SUM incoming stopped(speed<0.1m/s), not per-lane mean.
Delay remains lane-road-node dimensionless speed loss, not seconds per vehicle.
No reward main ranking; no unrecorded waiting/stops values.

OD, departure schedule, route paths, vTypes, demand, native four-phase actions,
10s decisions and physical signal transitions remain fixed. The algorithm acts
on all sixteen intersections. No route guidance, reroute, vehicle-speed control,
future demand, neural Graph/Confidence or generated driving dynamics.

## Scope of This Stage

H31A implements the small model and constrained numerical update, with source-
only fixtures and independently solved primal examples. It does NOT implement
a complete traffic learner, live state mapper, teacher collection or runtime
fallback. Passing software authorizes implementing those pieces, not traffic.
No live trajectory, cloning, policy training or formal test is authorized by
this architecture protocol alone. Every later stage requires its own actual
configuration, hashes, new seeds, logs/output, budget and stop rules BEFORE run.
