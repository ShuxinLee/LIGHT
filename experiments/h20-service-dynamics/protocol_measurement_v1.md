# H20 measurement pilot, frozen before execution

This is instrument validation, not an efficacy screen. Reuse the S4 seed321
frozen epoch200 policy with an isolated output prefix. Run 7200 half-second
steps (3600 seconds), unchanged routes, demand, reward, actions and strict
three-second yellow. No training or policy update is permitted.

Record incoming-to-connected internal/outgoing lane crossings with before/after
timestamps. Exclude teleport and disappearance; exclude unconnected lane changes.
Vehicle vType is explicitly an ORACLE_SYNTHETIC_TYPE input, not observed behavior.
Descriptive headways are not automatically saturation-flow training labels.
Pilot data are excluded from future heldout predictive/control tests.

Measurement acceptance: focused unit tests pass; one final evaluation endpoint;
7200 telemetry samples; zero collisions and direct-green violations; teleport
fraction below one percent; original input/checkpoint hashes unchanged; over
100 confirmed crossing events and three driver types observed. An unchanged
deterministic final endpoint versus S4 is an additional noninterference check.

Do not train BSD-PPO based only on this pilot. Register independent trajectory
splits and censored service-target construction before model selection.

## Updated prospective final acceptance, user-directed

For a future final algorithm, BOTH queue and delay must improve at least 10%
against a freshly matched strong baseline in the repaired environment, with
independent seeds and unchanged endpoints. Historical thresholds are preserved.
The 10% value is an acceptance threshold, not a guaranteed outcome or a reason
to select favorable seeds. Report all failures. No optimality claim follows
from beating a finite comparator set. Independent final tests may not be reused
for tuning; a revised candidate requires a newly registered validation split.
