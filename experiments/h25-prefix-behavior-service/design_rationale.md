# Why a queue-prefix module rather than a stronger static correction

Evidence: H24's original model averages stopped vehicle style per lane and fixes
that service profile across the prediction horizon. Newly moving arrivals carry
no style update and discharged style is not transported downstream. Those are
source-level limitations, not proof that they caused the observed small negative
behavior effect. H24 efficacy remains a legitimate failed result.

Change only service representation: front-to-back cohorts, leader startup at a
new green, observed moving-arrival cohorts and conserved downstream style mass.
The neutral limit must reproduce the frozen H24 neutral dynamics and actions;
otherwise a behavior gain could actually be a changed backbone. Keep all16
intersections, movement splits, receiving supply and approximate reward projection.

First demand better next-interval service prediction under a fixed acting policy.
Do not assume that a better physical story implies better control. Only passing
independent prediction evidence can authorize a new paired control screen.

## Primary literature context and exclusions

- [Adaptive MPC for unknown traffic demand/parameters,2025 author preprint](https://arxiv.org/abs/2503.10934)
  emphasizes that unknown saturation/turn parameters require identification. This
  motivates explicitly checking predictive adequacy; its exact-identification and
  stability proofs are not applicable to this SUMO approximation. Venue unverified.
- [Stochastic signal optimization and robust vehicle trajectory control,TRC2025](https://www.sciencedirect.com/science/article/abs/pii/S0968090X25002189)
  models uncertain human motion, but also controls vehicle trajectories. We do
  not transplant its trajectory controller or change vehicle paths/speeds.

This module is a local falsifiable design, not a faithful reproduction of either
paper. No published improvement is treated as our result. Parameter medians are
controlled-synthetic H22 observations, not real-city driver calibration.
