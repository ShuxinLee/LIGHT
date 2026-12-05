# H28 Implementation Check Before Data

The prospectively frozen protocol_v1.md is unchanged. New runner, settings,
shadow predictor, analyzer, independent raw-data auditor and tests implement
only the registered comparison. No simulation has been launched at this check.

The acting neutral all-16-intersection N-MPC code, world executor, action space,
reward, route path, departures and vehicle types are unchanged. The wrapper
records the initial stopped queue and predicted counts before simulationStep.
The end of the observation window is the known next ten-second decision,
not an observed discharge time or future green end. Profile calibration reads
only fresh calibration seeds 1671 and 1672 and is refused if the fit directory
already exists. Holdout preparation requires an independently audited fit and
freezes its profile hash.

Engineering checks use synthetic unit fixtures, not retired simulation data.
The new live-wrapper test initially lacked the mock departed/collision query
methods and failed before any H28 simulation. Adding these fixture methods
resolved the failure; it did not change the predictor or simulation code.
Independent gate arithmetic handles missing or zero-baseline cases explicitly,
without zero-filling a missing MAE.

Test command (WSL tc_cu128 environment, SUMO_HOME=/usr/share/sumo):

```text
python -m unittest tests.test_h25_prefix_behavior_control tests.test_h25_prediction_gate tests.test_h26_service_parameter_validation tests.test_h26_postrun_measurements tests.test_h27_service_clock_collection tests.test_h27_service_clock_semantics tests.test_h28_prefix_count
```

Result: 56 tests passed (32 existing regression tests, 24 H28 tests).
The registered smoke fixture is neutral-equal-headway, for engineering only.
No traffic conclusion or calibrated parameter is inferred from these tests.

Entry account-wide remaining capacity: short 64%, weekly 62%; not a task cost.
Entry WSL available memory 18865 MiB, swap used 0 MiB. GPU 4521/16303 MiB
is system usage, not this research's allocation. No active research process.
Maximum two simulation workers; smoke uses one.
