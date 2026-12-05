# H17 Protocol: Phase-Conditioned Behavior-Service Residual

## Status

Selected and frozen after H16 failed its complete independent confirmation.
H17 is not implemented and no run is authorized. Source, topology, provider,
unit, mechanism-probe, smoke, and frozen-analyzer entry gates must pass before
the 50-episode screen may start.

## Falsifiable hypothesis

H9 showed that dense current intersection-level vehicle-type composition does
not become useful merely through global FiLM conditioning. H10 showed that a
minimal phase-pressure logit residual without behavior information is also
insufficient. H17 tests their unresolved interaction: behavior information may
have control value only when it is aligned with the signal actions and the
incoming lanes that each action can serve.

The candidate therefore computes a current-step, per-action breakdown of Calm,
Neutral, and Aggressive vehicles on the incoming lanes served by each valid
green phase. A shared, zero-initialized behavior-service residual maps each
phase's type-specific counts to one scalar and adds it to the corresponding H4
actor logit. The prediction is that this action-aligned representation reduces
mean queue relative to the exact Shared-PPO-LC baseline. Failure falsifies this
representation under the controlled typed-vehicle setting; it must not trigger
post-result changes to seeds, scaling, or thresholds.

## Frozen controlled scenario

- Network: `changsha4x4_behavior_spatially_heterogeneous`.
- Typed route:
  `data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml`.
- Route SHA-256:
  `EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3`.
- vType SHA-256:
  `B33731F3E6595391CF238C8EBABCEAB38ADD75AE5DBC6BCF15576E4B34B107F0`.
- Profile SHA-256:
  `A22485E52E0DD2273290AF6BC11E7D1429E2BD099E1377B33B5D6066DB8F3BB4`.
- Existing equivalence evidence records 9,310 matched vehicles with unchanged
  vehicle IDs, departures, OD pairs, and route edges. Only deterministic vType
  assignments differ from the original route.
- Profiles remain `SYNTHETIC_CONTROLLED_PROFILE`; H17 is an information and
  representation upper-bound test, not calibrated real-driver validation.

Both methods use this exact same typed route, departures, vehicle dynamics,
road network, and demand. Fixed OD and route paths are mandatory.

## Frozen methods

- Baseline: exact H9 controlled-scenario `Shared-PPO-LC`, which uses the H4
  lane-count state and cannot access vType or H17 provider outputs.
- Candidate: `Shared-PhaseBehaviorResidual-PPO`.
- Candidate base actor, critic, PPO clipped objective, optimizer settings,
  Scheme A reward, action interval, pooled rollouts, per-intersection GAE, and
  discrete signal-phase action space are identical to H4.
- The critic remains the exact H4 control-only critic. H17 behavior features
  affect only the zero-initialized actor-logit residual.

## Frozen phase-conditioned behavior state

At decision time `t`, for intersection `i` and valid phase action `a`, the
read-only provider identifies the unique incoming lanes served by `a` from the
static signal topology. It reads only vehicles currently on those lanes and
maps their frozen SUMO vType IDs exactly as follows:

- `behavior_calm` to Calm;
- `behavior_neutral` to Neutral;
- `behavior_aggressive` to Aggressive.

For each phase it returns the three type counts divided by a fixed count scale
of 20 and clipped to `[0, 1]`, plus an observed indicator. Lanes and vehicles
contributing to multiple movements within the same phase are counted once.
The resulting tensor has shape `[number_of_actions, 4]`. Empty served lanes use
an exact all-zero row. No future vehicle, route, departure, reward, return,
queue outcome, test metric, or future simulator state may be read.

One shared phase encoder, fixed as `Linear(4,16) -> ReLU -> Linear(16,1)`, is
applied independently to every phase row. Its final linear layer is initialized
exactly to zero, yielding one residual scalar per action:

`candidate_logits[a] = h4_logits[a] + residual_theta(phase_behavior[a])`.

The same encoder parameters are used for every phase and intersection. No
per-seed, per-intersection, or behavior-class coefficient is permitted. The
zero initialization must make candidate and baseline actor outputs identical
before training while preserving a nonzero gradient path to the final layer.

## Entry gates before screening

1. Route, vType, profile, and road-network hashes match the frozen inputs and
   the existing route-equivalence audit remains `PASS`.
2. Source and config audits prove fixed OD and route edges, signal-only action,
   Scheme A reward, and disabled guidance, rerouting, dynamic assignment,
   emergency control, and behavior reward.
3. A topology audit proves that every action receives only its valid incoming
   lanes, with deterministic deduplication and no missing action.
4. Provider tests prove current-step-only, read-only access, strict type mapping,
   exact all-zero fallback, count reconciliation, and no access to outcomes or
   future information.
5. Model tests prove exact H4 actor equality at initialization, exact H4 critic
   independence, finite residuals, nonzero gradient to the zero-initialized
   final layer, and shared encoder parameters across actions/intersections.
6. A 300-step probe observes all three labels, at least 12 of 16 intersections,
   nonzero temporal and spatial variation, and nonconstant per-action behavior
   tensors at at least 12 intersections.
7. One paired seed-331 smoke run per method completes one episode and 300
   train/test steps with valid provider/residual diagnostics and no harmful
   runtime error.
8. The complete screening and confirmation analyzer is frozen and hashed before
   screening starts.

Failure of any entry gate stops H17. Entry thresholds may not be weakened after
observing the probe or smoke.

## Frozen experiment protocol

- Screening seeds: 331, 332, 333.
- Independent confirmation seeds: 341, 342, 343.
- Screening: 50 episodes per method and seed.
- Confirmation: 200 episodes per method and seed.
- Train steps: 3,600; test steps: 3,600.
- Interface: libsumo; device: CUDA.
- Maximum parallelism: 2.
- Screening and confirmation are paired within their batch and never share a
  seed across batches.

## Frozen screening gate

Advance only if every condition holds:

1. Candidate queue is lower in at least 2 of 3 paired screening seeds.
2. Mean travel-time degradation is no worse than 1%.
3. Mean delay degradation is no worse than 1%.
4. Mean throughput degradation is no worse than 1%.
5. Provider, topology, residual-activity, exact-initialization, baseline-
   isolation, and runtime-boundary diagnostics pass.
6. All six runs complete with zero harmful errors.

The 10% mean queue reduction remains an independent confirmation target, not a
training objective or a basis for adapting the representation.

## Frozen confirmation rule

Confirmation is authorized only by a passing complete screening analysis.
Success requires untouched seeds 341/342/343, at least 2/3 paired queue wins,
at least 10% mean queue reduction, the same one-percent guardrails, valid
provider and residual diagnostics, baseline isolation, and zero harmful errors.
A passing result remains controlled synthetic upper-bound evidence.

## Prohibited adaptation

- No post-result seed selection, count-scale change, hidden-width change,
  residual scaling, topology remapping, type-profile change, threshold change,
  or metric redefinition.
- No reward, action, OD, departure, route path, demand, or vehicle-dynamics
  change relative to the paired controlled-scenario baseline.
- No future-state feature, outcome-derived feature, route guidance, rerouting,
  dynamic assignment, behavior reward, or reward ranking.
- No interpretation of partial screening or confirmation effectiveness.

## Next decision

- If an entry gate fails, record the implementation or observability limit and
  do not launch screening.
- If screening fails, reject H17 and retain all negative runs.
- If screening passes, run only the untouched frozen confirmation.
- If independent confirmation fails, do not describe H17 as effective.
