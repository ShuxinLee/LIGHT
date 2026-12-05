# H9 Protocol: Synchronized Online Behavior-Support Upper Bound

## Status

Selected and frozen after the completed H8 screening. H9 is not implemented or
launched. It must pass the source, route, no-future-data, unit, coverage, and
smoke entry gates below before screening is authorized.

## Falsifiable hypothesis

The sparse 15-minute external behavior table used by H6-H8 may be the principal
bottleneck rather than the shared FiLM mechanism itself. Under a controlled
typed-vehicle SUMO scenario, a dense intersection-local behavior state computed
only from vehicles currently present on incoming lanes may make behavior context
useful to a shared PPO controller.

H9 is an information-support upper-bound experiment. It is not evidence that an
online SUMO vType oracle is deployable from real trajectory data. If H9 passes,
the result supports developing a causal external estimator with comparable
coverage and synchrony. If H9 fails, the current behavior state plus H6 fusion
is not rescued merely by replacing sparse lookup data with synchronized local
type composition.

## Frozen controlled scenario

- Network: `changsha4x4_behavior_spatially_heterogeneous`.
- Source route paths, vehicle IDs, and departure times are unchanged.
- Typed route:
  `data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml`.
- Route SHA-256:
  `EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3`.
- vType SHA-256:
  `B33731F3E6595391CF238C8EBABCEAB38ADD75AE5DBC6BCF15576E4B34B107F0`.
- Profile SHA-256:
  `A22485E52E0DD2273290AF6BC11E7D1429E2BD099E1377B33B5D6066DB8F3BB4`.
- The route-equivalence audit already records 9,310 matched vehicles, unchanged
  IDs/departures/edges, and changes only to deterministic vehicle type labels.
- Profiles are `SYNTHETIC_CONTROLLED_PROFILE`, not calibrated real-driver
  parameters.

Both methods run the exact same typed route and vehicle dynamics. The comparison
therefore isolates access to the current local type-composition state rather
than a traffic-demand or route difference.

## Frozen methods

- Baseline: `Shared-PPO-LC`, with the exact H4 lane-count state and no behavior
  input.
- Candidate: `Shared-DBH-OnlineVType-FiLM-PPO`.
- Candidate control backbone and FiLM architecture: exact H6
  `Shared-DBH-FiLM-PPO`; only the behavior-state source changes.
- Shared actor and critic parameters, pooled rollouts, and per-intersection GAE
  remain unchanged.
- PPO objective, reward, signal-phase action, and evaluation metrics remain
  unchanged.

## Frozen online behavior state

At decision time `t` and intersection `i`, the provider may inspect only vehicle
IDs currently present on that intersection's incoming lanes. For each current
vehicle it reads `vehicle.getTypeID` and maps exactly:

- `behavior_calm` to Calm;
- `behavior_neutral` to Neutral;
- `behavior_aggressive` to Aggressive.

It produces Calm/Neutral/Aggressive shares, normalized entropy, current vehicle
count, observed indicator, and count-based reliability using the already frozen
H6 reliability transform. Empty incoming lanes use the exact uniform fallback
with count zero, observed zero, and reliability zero.

The provider must not read future departures, future routes, returns, reward,
queue outcomes, test metrics, or future simulator state. It must not change a
vehicle type, route, speed, departure, action, or reward. Current type labels are
state only.

## Entry gates before screening

1. Route, profile, and vType hashes match this protocol and the route audit is
   `PASS`.
2. Fixed OD, fixed route edges, signal-only action, disabled route guidance,
   disabled rerouting, disabled dynamic assignment, and disabled behavior reward
   pass a source/config audit.
3. Tests prove exact H6 output equality at initialization and exact uniform
   fallback when no current vehicle is observed.
4. Tests prove the baseline cannot read online behavior context and the provider
   cannot mutate SUMO state.
5. A dedicated 300-step probe must observe all three frozen type labels, at least
   12 of 16 intersections, nonzero temporal or spatial composition variation,
   and a non-fallback intersection-decision fraction of at least 0.50.
6. One paired seed-171 smoke run per method must complete one episode and 300
   train/test steps with no harmful runtime error.
7. Provider diagnostics must reconcile per-intersection type counts with the
   corresponding incoming-lane vehicle IDs at sampled steps.

Failure of any entry gate stops H9 before screening. The coverage threshold and
all other entry rules are frozen before the probe is run.

## Frozen experiment protocol

- Screening seeds: 171, 172, 173.
- Independent confirmation seeds: 181, 182, 183.
- Screening: 50 episodes per method and seed.
- Confirmation: 200 episodes per method and seed.
- Train steps: 3,600; test steps: 3,600.
- Interface: libsumo; device: CUDA.
- Screening maximum parallelism: 2.
- Confirmation maximum parallelism: 2 unless a documented resource fault
  requires reduction; parallelism must never be increased after seeing results.

## Frozen screening gate

Advance only if all conditions hold:

1. Candidate queue is lower in at least 2 of 3 paired screening seeds.
2. Mean travel-time degradation is no worse than 1%.
3. Mean delay degradation is no worse than 1%.
4. Mean throughput degradation is no worse than 1%.
5. Online-provider coverage/type-integrity diagnostics pass in every candidate
   run and the FiLM path is nonzero under observed context with exact fallback.
6. All six runs complete with no harmful error.

The 10% mean queue-reduction target remains the independent-confirmation success
criterion, not an objective for post-result tuning.

## Frozen confirmation rule

Confirmation is authorized only after the complete screening analyzer passes.
Success requires independent seeds 181/182/183, at least 2/3 queue wins, at least
10% mean queue reduction, the same one-percent guardrails, provider/FiLM
diagnostics, and zero harmful errors. A passing H9 remains controlled upper-bound
evidence and must not be described as real-world deployable validation.

## Prohibited adaptation

- No post-result seed selection, threshold change, type-profile change, route
  change, scenario change, reliability-scale retune, FiLM-scale retune, or metric
  redefinition.
- No future vehicle information or precomputed outcome-derived feature.
- No route guidance, rerouting, dynamic assignment, behavior reward, or reward
  ranking.
- No interpretation of partial screening or confirmation metrics.

## Next decision

- If H9 fails the entry audit, record the information-support feasibility limit
  and do not weaken the frozen coverage gate.
- If H9 fails screening despite active dense synchronized context, reject this
  H6 state/fusion pairing under the controlled upper-bound test and select a new
  mechanism before any run.
- If H9 passes screening, run the untouched independent confirmation protocol.
- If H9 confirms, next design a deployable causal estimator from external
  trajectory data; do not present the oracle provider as the final method.
