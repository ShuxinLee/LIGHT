# H29B Engineering Recovery1, Not a Changed Method or Gate

Registered after the two engineering runs stopped at the first 10s interval,
before any replay observation or optimizer update. Base protocol
protocol_runtime_smoke_v1.md remains binding: seed1810, budgets, features,
learner, thresholds, safety rules and progression authorization are unchanged.
Only the failed two tasks are eligible; no completed task is repeated.

## Observed Failure and Narrow Repair

Original smoke records remain FAILED and are retained in runtime_smoke_v1 with
logs, 20 raw ticks per arm, initial snapshot and failed independent_audit.json.
Every original frozen source/input was copied to frozen_source_snapshot and
checked against its registered SHA256 before any source edit. No overwriting.

SUMO getNextTLS returns upcoming TLS/link identities, not a guarantee that a
selected link's incoming lane equals the vehicle's physical current lane. This
is explicitly an API-semantic uncertainty, not a demonstrated lane-change event.
Source uses best-lane continuation and can fall back to later route connections:
https://sumo.dlr.de/docs/TraCI/Vehicle_Value_Retrieval.html
https://raw.githubusercontent.com/eclipse-sumo/sumo/main/src/libsumo/Vehicle.cpp
These current upstream docs do not prove the exact installed C++ version behavior.
Live disagreement itself is the direct evidence for the failed assumption.

Repair: a mismatching incoming lane is treated as unavailable reliable current
movement attribution, split equally over ONLY current-lane compatible native
movements, and logged current_lane_link_disagreement_fallback with the reported
next pair. It is never counted as exact attribution. No full route or future
connection is supplied to the learner. Known matching but unrepresented links
remain explicit exclusions. The >=95% exact and >=90% known-label gates remain
unchanged; failure of coverage stops progression, not threshold relaxation.

Update the mismatch unit test to require an explicit fallback rather than a
fatal assumption, preserving 33 tests. New output/run names/registration/hash
manifest are unique. Re-run both failed engineering tasks with identical paired
seed1810 after tests and re-freeze; this seed is never performance-selection data.
No retired/formal seeds, architecture/coefficients/reward/actions/routes/vTypes
or common metric semantics are changed. Existing failures are not control losses.
