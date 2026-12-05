# H10 Protocol: Phase-Structured Pressure Residual

## Status

Selected and frozen after H9 failed its complete 50-episode screening gate. H10
is not implemented or authorized to run. Source, topology, numerical, unit, smoke,
and frozen-analyzer entry gates must pass before screening can start.

## Falsifiable hypothesis

The strongest validated control backbone, `Shared-PPO-LC`, observes lane counts
but must learn the action-specific relation between incoming demand, downstream
occupancy, and each signal phase from unstructured samples. A zero-initialized,
learnable phase-pressure residual added to the shared actor logits may provide the
missing transportation-control inductive bias and reduce queues without changing
the PPO objective, reward, route, or signal action space.

H10 is deliberately not another behavior-fusion experiment. H9 showed that dense,
synchronized, correctly reconciled behavior composition did not rescue H6 FiLM
under the frozen screen. H10 first tests whether the control backbone itself needs
a phase-structured pressure prior. A later behavior interaction test is permitted
only if H10 independently confirms.

## Frozen scenario and boundaries

- Network: `changsha4x4`.
- Road network: `data/raw_data/changsha4x4/changsha4x4.net.xml`.
- Route: `data/raw_data/changsha4x4/changsha4x4.rou.xml`.
- Road-network SHA-256:
  `77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7`.
- Route SHA-256:
  `FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D`.
- Fixed OD, vehicle departures, route edges, and demand are unchanged.
- `ONLY_SIGNAL_CONTROL=true`; no rerouting, route guidance, dynamic assignment,
  emergency preemption, behavior reward, or route mutation.

## Frozen methods

- Baseline: `Shared-PPO-LC`, the exact H4 shared actor/critic backbone with pooled
  rollouts and per-intersection GAE.
- Candidate: `Shared-PressureResidual-PPO`.
- Candidate actor backbone, critic, PPO clipped objective, optimizer settings,
  Scheme A reward, action interval, and discrete signal-phase action space are
  identical to the H4 baseline.
- The critic remains control-only and receives no pressure residual or behavior
  context in H10.

## Frozen phase-pressure mechanism

For each valid green-phase action, compute a phase pressure from current lane
counts and the static signal topology:

`phase_pressure = sum(incoming lane count) - sum(linked outgoing lane count)`.

Each lane contributing to a phase is counted once. The vector is normalized only
within the current intersection using a fixed, preregistered finite transform that
must be specified by the implementation audit before smoke. No reward, queue
metric, future simulator state, route, return, or evaluation output may enter this
calculation.

The actor uses:

`candidate_logits = control_logits + alpha * normalized_phase_pressure`.

`alpha` is one shared learnable scalar initialized exactly to zero. Therefore the
candidate must match the baseline actor at initialization. `alpha` is optimized
only through the unchanged PPO actor loss. It is not hand-set from results, and no
per-seed or per-intersection coefficient is permitted. The residual diagnostic
must report finite pressure vectors, learned `alpha`, observed logit shifts, and
exact zero initial shift.

## Entry gates before screening

1. Route and road-network hashes match this protocol.
2. A topology audit proves each action maps only to its own valid incoming-to-
   outgoing lane links, with no missing or duplicate action entries.
3. Source/config audit confirms fixed routes, signal-only action, unchanged Scheme
   A reward, unchanged PPO objective, and disabled guidance/rerouting/assignment.
4. Unit tests prove exact baseline equality at `alpha=0`, nonzero gradient to
   `alpha` for a nonconstant pressure vector, finite normalization under empty and
   equal-pressure cases, and no critic dependence on the residual.
5. Unit tests prove the pressure provider is read-only and cannot access reward,
   outcomes, future states, routes, or evaluation metrics.
6. A 300-step probe observes finite, nonconstant action-specific pressure at at
   least 12 of 16 intersections and at least two distinct preferred phases over
   the probe.
7. One paired seed-191 smoke run per method completes one episode and 300
   train/test steps with exact experiment boundaries and no harmful runtime error.
8. The complete screening/confirmation analyzer is frozen before screening.

Failure of any entry gate stops H10. Entry thresholds may not be weakened after
the probe or smoke is observed.

## Frozen experiment protocol

- Screening seeds: 191, 192, 193.
- Independent confirmation seeds: 201, 202, 203.
- Screening: 50 episodes per method and seed.
- Confirmation: 200 episodes per method and seed.
- Train steps: 3,600; test steps: 3,600.
- Interface: libsumo; device: CUDA.
- Maximum parallelism: 2.
- Screening and confirmation use paired seeds but never reuse a screening seed in
  confirmation.

## Frozen screening gate

Advance only if all conditions hold:

1. Candidate queue is lower in at least 2 of 3 paired screening seeds.
2. Mean travel-time degradation is no worse than 1%.
3. Mean delay degradation is no worse than 1%.
4. Mean throughput degradation is no worse than 1%.
5. All candidate runs have finite, nonconstant phase-pressure diagnostics and a
   nonzero learned residual after training.
6. All six runs complete with no harmful error.

The 10% mean queue-reduction value remains an aspirational independent-confirmation
criterion. It is not a loss term, hyperparameter-selection objective, or reason to
adapt seeds, scaling, normalization, or thresholds.

## Frozen confirmation rule

Confirmation is authorized only if the complete frozen screening analyzer passes.
Success requires independent seeds 201/202/203, at least 2/3 paired queue wins, at
least 10% mean queue reduction, the same one-percent guardrails, valid mechanism
diagnostics, and zero harmful errors.

## Prohibited adaptation

- No post-result seed selection, residual-scale retune, normalization change,
  topology remapping, threshold change, or metric redefinition.
- No behavior input in H10; it would confound the pressure-backbone test.
- No reward, action-space, OD, departure, route-path, or demand change.
- No rerouting, route guidance, dynamic assignment, or behavior reward.
- No interpretation of partial screening or confirmation metrics.

## Next decision

- If an entry gate fails, record the implementation or observability limit and do
  not run screening.
- If screening fails, reject this structured pressure residual and select an
  orthogonal mechanism before any new run.
- If screening passes, run the untouched independent confirmation protocol.
- If confirmation passes, retain H10 as a stronger control backbone and only then
  preregister a separate behavior-by-pressure interaction hypothesis.
