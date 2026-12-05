# H24 algorithm design: network predictive control, not another PPO gate

## Diagnosis of the old approach

H22 replicated a physical service-time ordering but H23's rank-fused static score
changed only a small portion of network actions and worsened the primary metrics.
External behavior proportions do not by themselves define useful action value.
Concatenation can be redundant with operation variables, while a static service
bonus ignores downstream receiving space, travel-time coupling and switching loss.
These explanations are hypotheses, not an asserted causal attribution of every
prior failure. Neither a physical mechanism nor a lower prediction loss proves
better control. The strongest safety-qualified baseline remains unresolved.

## New controller

Working names: neutral Network MPC (N-MPC) and Behavior-Conditioned Network MPC
(BH-NMPC). This is a new bounded phase-planning prototype inspired by recent
network-flow planning/pressure work, not a reproduction of a paper's controller
or a validated final DBH-DRL algorithm. It does not use PPO logits or train a PPO
policy. The PPO class in the runner is a reward/metric compatibility shell only.

At each10s decision, construct the whole16-intersection lane-link network from
existing legal signal phases. Read current lane occupancy, stopped vehicles,
speed, position and observed next-signal movements. Do not read future demand,
future trajectories or hypothetical route changes.

For lane l, stopped queue q_l and occupancy n_l evolve with service and delayed
arrivals. Every departing modeled vehicle is transferred once to its destination,
with downstream storage reserved immediately and queue arrival delayed by link
travel time. Boundary exits reduce total modeled mass; future uninserted demand
is intentionally outside the short current-observation horizon.

$$n_l^{k+1}=n_l^k+f_{l,\mathrm{in}}^k-f_{l,\mathrm{out}}^k-e_l^k.$$

Incoming movement flows jointly obey receiving supply
$$\sum_m f_{m\to l}^k \leq \max(0,K_l-n_l^k).$$
The same neutral7.5m storage approximation is used by both MPC variants; it does
not alter road geometry, SUMO capacity, vehicle types or route paths.

Service is bounded by stopped demand and effective available green divided by
headway. A phase change loses the existing3s yellow plus measured startup loss.
BH-NMPC uses the observed stopped-vehicle style proportions in the lane:
$$h_l=\sum_c p_{l,c}h_c,\qquad \tau_l=\sum_c p_{l,c}\tau_c.$$
Fixed H22 mechanism medians are h=(3.0,2.6,2.4)s and startup=(1.0,0.9,0.8)s for
Calm/Neutral/Aggressive. N-MPC instead uses neutral service everywhere. Unknown
types fall back to neutral. Perfect synthetic type access is explicitly assumed.

The objective is the negative unchanged scheme_a reward summed over16 nodes at
the next three decision boundaries. The physical model's stopped/full-lane state
is projected into the existing reward detector/history representation using the
fixed current offset, refreshed every real decision. This observation adapter is
approximate for future rewards; it is not a new reward or an exact learned model.

Initialize a3x16 phase plan from deterministic pressure, perform one coordinate
sweep across the three slots and16 nodes, and apply only the first16 actions.
This evaluates145 plans per decision on this network. It is bounded approximate
joint optimization, not a globally optimal solution or a new PPO objective.

## Literature boundaries

- [hCAFE, AAAI2026](https://ojs.aaai.org/index.php/AAAI/article/view/40939):
  motivates finite-capacity configuration-aware inflow/outflow accounting. Its
  cycle-configuration action and planner are not directly transplanted.
- [C-MP author manuscript](https://arxiv.org/pdf/2407.01421),
  [TRB2025 publication](https://doi.org/10.1016/j.trb.2025.103308): motivates
  current moving-platoon information; its theoretical guarantee is not inherited.
- [HyLight, TRC2026 author record](https://pure.kaist.ac.kr/en/publications/hybrid-approach-for-coordinated-traffic-signal-control-capturing-/):
  useful evidence for hybrid control design, but offsets/splits would change the
  current action contract, so it is not the matched implementation here.

Other verified alternatives and exclusions are in `literature_review.md`. No
publication-performance percentage is substituted for local experimental data.

## Empirical status

Recovery smoke passed and all9 fresh exploratory runs completed. Independent
310-check audit reproduced the results and gates. N-MPC reduced the legacy queue
proxy9.40% and dimensionless delay13.27% relative to native MP, with3/3 paired dual
wins. BH-NMPC was slightly worse than N-MPC in both primary outcomes, so the
behavior-conditioned v1 failed its registered promotion gate. This is evidence
for testing the new backbone separately, not for claiming behavior-module value,
dual10% actual-queue acceptance, field validity, or global optimality.
