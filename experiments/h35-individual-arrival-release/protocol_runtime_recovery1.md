# H35 local typed-snapshot transport recovery1

Original protocol_v1.md and settings_v1.json, SOURCE14/1602PASS, all scientific
features/labels/model settings/seeds/gates except the failed smoke are protected.
Original prediction_v1/s35100 results/logs/registration remain unchanged.

Evidence: v1 smoke35100 fails before recording any simulation ticks/windows/rows
with AttributeError `dict has no incoming_edge`. The runtime layout was serialized
for JSON and passed to collect_tick, which requires NativeMovement objects.
Original raw audit then fails on missing initial_tick.json. No fitted model or
traffic control/behavior result exists. This is engineering, not method failure.

Only changed runtime operation: restore NativeMovement from the identical
serialized fields at the collect_tick boundary. No observer or model formula,
controller, demand/route/vType/reward/phase, coefficient or gate changes. New
runner/auditor/fit copies carry only new immutable paths and this typed adapter.
New interface fixtures explicitly check the actual adapter and retired-smoke
rejection, together with the original7 configuration/formula/fallback fixtures.
Freeze all new files/libraries/runtime inputs before executing any traffic.

Do not retry35100. Fresh smoke35110/300s replaces the untested failed smoke.
Training35101/35102, calibration35103 and holdout35201/35202 have not run; retain
them unchanged. Each remains1800s. Original0recorded ticks retained; new registered
max18600ticks/0RLupdates/2workers. All original stages, prediction/safety/coverage
and no-policy-training gates apply. Holdout starts only after one-time fit SHA.

Original protected failure and source receipts are SHA-verified, not used as fit
data. Unique outputs prediction_runtime_recovery1 and WSL-local runtime mirror;
exclusive claim/lock, no silent overwrite or whole-batch rerun. Closedloop remains
unauthorized. Any further engineering error must retain this version's failure.
