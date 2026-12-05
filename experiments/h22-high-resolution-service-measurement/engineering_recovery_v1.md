# H22 engineering recovery v1

Recorded after the first engineering smoke failed and before any measured H22 tick.

The failed smoke is preserved at
`outputs/behavior_signal_summary/dbh_h22/high_res_service_smoke_v1`. SUMO loaded the
registered network and balanced route, but PPO checkpoint loading stopped before
the test rollout because the world exposed two actions while the frozen checkpoint
expects four.

Root cause: `World.generate_valid_phase()` scans exactly 500 simulator ticks. This
corresponds to 250 physical seconds in the established 0.5 s setup, but only 50
seconds at the H22 0.1 s step. The shortened discovery window observed only two of
the four existing green phases. Direct inspection of both SUMO configurations
confirmed that the network itself still contains four green phases at every one of
the 16 intersections.

Local recovery: only during phase discovery, set `World.step_ratio=5` while the
existing 500-iteration discovery routine runs, then restore it to one. This retains
the established 0.5 s phase-discovery sampling and 250 s physical coverage. The
actual measurement rollout remains at 0.1 s, the policy decision interval remains
20 s, strict yellow remains 3 s, and no route, reward, action definition,
checkpoint, seed or scientific gate changes.

The recovery smoke writes to a new immutable directory and reuses engineering seed
1399 because the failed attempt produced no trace tick or scientific observation.
