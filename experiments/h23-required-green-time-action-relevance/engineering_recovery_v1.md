# H23 engineering recovery v1

The first seed1499 smoke stopped before the first simulation tick. The frozen
configuration validator found that the generated SUMO runtime used the registered
`balanced_high_entropy.rou.xml`, while the copied simulator metadata still named
the B22 `spatially_heterogeneous.rou.xml` flow file.

This was an engineering metadata mismatch, not a scientific result. The failed
logs and status remain immutable under
`outputs/behavior_signal_summary/dbh_h23/required_green_time_smoke_v1`.

Recovery changes only the generated simulator metadata so `flowFile` and
`roadnetFile` match the already frozen runtime dependencies. The hypothesis,
service constants, fusion rule, seed1499, decision time, horizon, checkpoint,
reward, action space, OD, departures, and route edges are unchanged. Recovery
uses a new alias and output directory ending in `recovery1`.
