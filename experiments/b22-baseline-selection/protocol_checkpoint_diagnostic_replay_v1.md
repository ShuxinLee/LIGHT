# B22 checkpoint-only diagnostic replay v1

Frozen after the offline safety audit found that explicit SUMO teleport causes were
unavailable and before any diagnostic replay was executed.

## Hypothesis

The small nonzero final-test teleport count of Shared-PPO-LC can be reproduced from
its frozen final checkpoint, and SUMO warnings can identify whether events are due
to a jam, wrong lane, yield condition, or another simulator reason. This is a cause
audit, not a new efficacy experiment.

## Registered runs

Methods: Shared-PPO-LC, PPO, MaxPressure and FixedTime. Seeds: 1111, 1112 and 1113.
Total: 12 checkpoint-only 3600-second final-test replays. Learned methods load the
frozen episode-50 checkpoint from the corresponding screen run. Rule methods retain
their exact deterministic configuration. No training or optimizer update is allowed.

## Frozen environment

- Same repaired network and spatially heterogeneous route file.
- Same OD, vehicle departures, route paths, vTypes and demand scale 1.0.
- Same 0.5-second SUMO tick, 10-second signal action interval, four phase actions,
  strict three-second yellow and deterministic test action selection.
- Same reward and common read-only queue/dimensionless-delay evaluator.
- Only `no_warning` changes from true to false. Outputs are isolated under
  `checkpoint_diagnostic_replay_v1`; source results and checkpoints are read-only.
- Maximum three workers. Every run has a unique config, output, log and status.

## Replay validity

A replay is valid only if it exits normally, performs zero optimizer updates, keeps
all registered hashes unchanged, retains only-signal-control boundaries and matches
the source test in all of the following:

1. exact per-tick signal phase-index sequence hash;
2. final-test teleport-start count;
3. common queue and delay within 1e-8;
4. travel time within 1e-6 and throughput exactly;
5. zero collisions.

Warning text is diagnostic output and does not modify the zero-teleport screen gate.
No candidate can be promoted from this replay. If explicit reasons remain absent or
the replay does not match, stop and report that the cause is unresolved.
