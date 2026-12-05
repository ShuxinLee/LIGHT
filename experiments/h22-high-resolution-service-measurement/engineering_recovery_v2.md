# H22 engineering recovery v2

The first formal-launch command exited before staging either seed because direct
file execution placed `scripts/`, rather than the repository root, on Python's
module search path. Importing `scripts.run_dbh_safety_s4` therefore failed.

The preserved directory
`outputs/behavior_signal_summary/dbh_h22/high_res_service_v1` contains no seed
configuration, checkpoint, trace tick or scientific observation. Configs and target
directories for seeds 1401 and 1402 were independently confirmed absent.

Recovery adds the repository root to `sys.path` and writes the actual batch to
`high_res_service_v1_recovery1`. No simulator, route, checkpoint, behavior profile,
seed, metric, threshold, horizon or parallelism parameter changed.
