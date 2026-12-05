# S5 repaired-environment matched 50-episode screen v1

## Registration

Registered after independent S4 PASS and before S5 configuration, launcher,
analyzer, or training. Results cannot change this protocol.

## Hypothesis

Under the repaired strict signal executor, identity-initialized behavior FiLM may
improve average queue length over the exact Shared-PPO-LC control without harming
travel time, delay, throughput, or physical safety.

## Frozen comparison

- Control: H4 Shared-PPO-LC.
- Candidate: H6 Shared-DBH-FiLM-PPO.
- New matched seeds: 451, 452, 453.
- Training: 50 episodes; 7,200 simulator steps per episode at 0.5 seconds.
- Final test: 7,200 steps at 0.5 seconds; action interval 20 steps.
- Maximum parallelism: 2. No automatic increase.
- Both methods start from matched actor/critic initializations by seed. The H6
  behavior FiLM remains identity initialized as previously implemented.
- Fixed Changsha 4x4 network, OD, departure times, route edges, demand scale 1.0,
  vTypes, action definition, reward definition, optimizer budget, and evaluation
  endpoint.
- Signal control only; no route guidance, rerouting, dynamic assignment, EMV
  control, behavior reward, graph, or confidence module.
- Strict yellow execution enabled; 0.5-second simulator step and 3.0-second yellow.

## Primary effectiveness gate

Advance the candidate only if all conditions hold on paired final-test endpoints:

1. H6 has lower queue than H4 in at least two of three seeds;
2. paired mean queue improvement is positive;
3. mean travel time and delay degradation are each no greater than 1%;
4. throughput degradation is no greater than 1%;
5. all six runs complete without harmful errors.

The 10% queue improvement remains an aspirational research target and is reported
descriptively. It is not required for numerical honesty and is not used to remove
seeds, alter endpoints, or tune after observing S5.

## Safety gate

Every final-test trajectory must have exact 3-second generated yellow runs, zero
direct green-to-different-green transitions, zero collision event steps and IDs,
and teleport fraction below 1%. Any safety failure blocks confirmation regardless
of effectiveness.

## Decision

- `ADVANCE`: effectiveness and safety gates both pass. This authorizes only a
  separately preregistered independent confirmation.
- `REJECT_EFFECTIVENESS`: safety passes but the effectiveness gate fails.
- `REJECT_SAFETY`: any safety gate fails.
- `INCONCLUSIVE`: incomplete, corrupted, or unmatched evidence.

Legacy-environment metrics are context only and cannot be pooled with S5. No
paper, optimality, or publication claim follows directly from this screen.
