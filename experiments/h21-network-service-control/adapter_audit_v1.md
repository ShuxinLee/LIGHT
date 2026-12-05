# H21 reward/label engineering audit, 2026-09-14

Status: PASS_FIXTURES_ONLY. No live SUMO replay or efficacy result.

Command (repository root, WSL tc_cu128 Python, SUMO_HOME=/usr/share/sumo):
`python -m unittest discover -s tests -p 'test_h21*.py' -v`

Result: 9 tests PASS in 2.292s. Reward test compares 128 seed903 fixtures against
actual World.get_pressure, LaneVehicleGenerator.generate and
CustomRewardGenerator._scheme_a methods. Unequal road sizes, clipping enabled/
disabled and pressure signs are covered; tolerance1e-5. Runtime dependencies
imported successfully. A pre-existing tensor scalar conversion warning in the
conservation test is harmless; no traceback or test failure.

Reward queue aggregates lane means per incoming road, then means across roads.
Pressure is incoming vehicle count minus outgoing vehicle count, normalized by
total lane count. The adapter preserves this, rather than substituting total
queue or density. Online verification still must resolve configuration, agent
stay bonus, reward scale and temporal sampling. No existing reward code changed.

Service-label tests reject future feature timestamps and invalid counts. Red,
transition, demand starvation, downstream blockage or missing crossing coverage
produce missing labels with reasons, not zero rates. Eligible zero remains valid.
These flags still require an actual trace collector; fixture masks are not proof
that they can all be observed reliably in simulation or real data.

Next bounded stage: freeze live trace protocol on fresh engineering seeds, collect
all intersections without new policy updates, audit movement crossing attribution,
causal timestamps and masks, replay base and agent reward against actual logged
values. Hash route inputs before/after. Do not fit service models or launch long
training until that stage passes. Existing repaired phase executor remains intact.
