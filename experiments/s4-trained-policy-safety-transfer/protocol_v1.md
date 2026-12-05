# S4 trained-policy safety-transfer protocol v1

## Registration and scope

This protocol is registered before S4 configuration, runner implementation, or
execution. S4 is an evaluation-only safety transfer test. It does not train or
select an algorithm and does not compare effectiveness metrics across simulator
versions.

## Falsifiable question

Can independently completed 200-episode Shared-PPO-LC checkpoints execute in the
strict 0.5-second simulator with physical yellow transitions while satisfying the
pre-existing S3 safety gate?

## Frozen design

- Source checkpoints: H16 Shared-PPO-LC independent confirmation, epoch 200.
- Checkpoint seeds and evaluation simulator seeds: 321, 322, 323, paired by seed.
- Source status must be `COMPLETED`, episode 200, for every seed.
- Evaluation only: no training episode, optimizer step, checkpoint rewrite, or
  checkpoint selection by S4 outcome.
- One final-test trajectory per seed: 7,200 simulator steps at 0.5 seconds, equal
  to 3,600 physical seconds.
- Decision interval: 20 simulator steps, equal to 10 physical seconds.
- Strict signal transition: enabled; yellow duration: exactly 3.0 seconds.
- Fixed Changsha 4x4 network, demand scale 1.0, original OD, departure schedule,
  route edges, vType file, phase action definition, and reward definition.
- Signal control only. Route guidance, rerouting, dynamic assignment, EMV
  injection, behavior state, and behavior reward remain disabled.

## Primary safety gate

Every seed must satisfy all conditions:

1. exactly 7,200 final-test telemetry rows and 3,600 physical seconds;
2. at least one generated yellow run, with every completed yellow run lasting
   exactly 3.0 seconds;
3. zero direct green-to-different-green transitions;
4. zero collision event steps and zero unique collision vehicle IDs;
5. unique teleport-start IDs / unique departed IDs below 1%;
6. exactly one final metric line and zero harmful errors.

The batch passes only if all three seeds pass. Any failed condition yields `FAIL`.

## Interpretation boundaries

- `PASS` means these historical trained controllers satisfy this safety-transfer
  gate in the repaired environment. It does not validate their old effectiveness
  ranking and does not authorize pooling old and new metrics.
- `FAIL` keeps all long efficacy training locked and motivates diagnosis of the
  controller/environment interaction under the repaired executor.
- Because the checkpoints were trained in the legacy simulator, S4 cannot replace
  a matched retraining study in the repaired environment.
- No 10% target, paper claim, or optimality claim is part of S4.

## Authorization after S4

S4 never directly authorizes 50- or 200-episode training. A pass permits only the
registration of a matched repaired-environment short screen. A failure requires a
new falsifiable safety hypothesis before any control-effectiveness experiment.
