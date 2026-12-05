# H21: Behavior-Service Network Predictive Control (BS-NPC)

## Scope correction

User requests algorithm redesign, not more H20 action-value fitting. H20 remains
closed with negative evidence. H21 replaces the control algorithm with learned
movement-service dynamics plus joint receding-horizon network planning. PPO is
a strong comparator, not the mandatory implementation. This model-based learning
controller must not be falsely described as a new PPO objective or trained DRL
policy. Final method name and paper framing depend on evidence.

## Why the previous path is inadequate

- H20 tested prediction under a frozen policy, not end-to-end policy improvement.
- Its sparse one-intersection interventions do not train joint-network coordination.
- Pooled behavior summaries omit which movements can discharge during each phase.
- Long-horizon network queue labels mix local action effects with subsequent control.
- Better average prediction error does not imply better actions; all three H20
  candidates failed their gates. These are observations/limitations, not proof
  that every behavior-aware controller is ineffective.
- Existing PPO reward is scheme_a: negative queue plus normalized absolute pressure,
  with configured clipping and optional stay bonus/scaling. It is not explicitly
  approximate-delay minimization. Do not change that reward to engineer a result.

## New algorithm

1. Movement-level causal histories feed a shared recurrent service estimator.
   Inputs: observed discharge/headways, queue/front motion, phase age, occupancy,
   downstream space and available external behavior observations. Missingness is
   explicit. No simulator vType label as a deployable feature. Observed acceleration
   is traffic-response history, not by itself an exogenous driver-style label.
2. Predict nonnegative available service rate per movement. Learn from local
   measured discharges, not a single action's300s aggregate return. Red/yellow,
   blocked or demand-starved intervals need availability/censoring masks; do not
   equate them to low driver capacity. Feature/label alignment is a hard gate.
3. A conservation layer limits movement flows by upstream vehicles and shared
   downstream receiving storage. Exported boundary vehicles are counted, never
   silently dropped. Shared incoming/outgoing constraints prevent lane-capacity
   double counting. Occupancy is not stopped queue; a separately validated stopped
   fraction/speed prediction and exact reward adapter are required for planning.
4. Roll out joint phase sequences across all16intersections over3existing10s
   action periods, model strict3s yellow explicitly, replan every10s. Candidate
   sequences use the existing4legal phase IDs, no green-duration action added.
   Two coordinate-descent sweeps over16agents/3steps/4actions with fixed ordering
   yield a bounded approximate search, not globally optimal joint control.
5. Score predicted rollouts by the unchanged configured reward implementation,
   with a validated observation-to-reward adapter. No invented delay weight,
   uncertainty penalty or reward shaping. Audit true queue and existing dimensionless
   delay separately in actual SUMO tests. Reject invalid plans; do not change routes.
6. Recollect states under controller-generated decisions once engineering/safety
   gates pass, learn short-horizon dynamics, then compare actual closed-loop control.
   No claim of effectiveness from supervised losses or manufactured toy tests.

## Matched controls

Strong repaired-environment PPO retrained with matched simulator-step budget;
capacity-aware pressure control as an additional mechanistic comparator;
traffic-only BS-NPC (same planning budget/model size/missingness); full BS-NPC;
behavior-shuffled diagnostic on training data. Full-vs-traffic-only isolates
behavior benefit from benefits of planning alone. Ordinary max-pressure and PPO
may win. Report collection/pretraining/control steps, compute and decision latency.

## Implementation boundary this round

New isolated PyTorch recurrent service and conservation primitives and a generic
joint-sequence search kernel. Not wired to SUMO; reward adapter, trace labels,
yellow-aware rollout and full online model fitting remain future gated work.
The conservative receiving limit uses space at step start: valid bounds but may
underuse space freed simultaneously. This approximation must be validated, not
advertised as exact traffic physics. Route topology describes fixed vehicle paths,
never modifies route choice. No simulator reward/action/route file edits.

## Literature grounding

- Varaiya, Max pressure control of a network of signalized intersections,
  TRC(2013): https://www.sciencedirect.com/science/article/pii/S0968090X13001782
  Publisher search metadata supports network-pressure framing; full page403,
  so no theorem or detailed implementation claimed from unread text.
- Structure-free model-based predictive signal control: A sensitivity analysis on
  a corridor with spillback, TRC(2023), DOI10.1016/j.trc.2023.104174.
  Publisher metadata only (full page403), motivates testing spillback, not a copied
  or verified full algorithm.
- Hafner et al.(2019), Learning Latent Dynamics for Planning from Pixels:
  https://proceedings.mlr.press/v97/hafner19a.html . Primary abstract verified;
  supports learned dynamics for online planning, not traffic-specific gains.

This is a proposed combination and empirical hypothesis, not a novelty priority
claim or guarantee of journal acceptance. Queue AND approximate delay must improve
at least10% in independent matched formal tests to meet the user's acceptance.
