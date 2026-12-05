# H21 observation/reward adapter and service-label contract

Frozen before execution, 2026-09-14. Engineering audit only, no efficacy claim.

Hypothesis: lane statistics can reproduce the existing scheme_a base reward
without changing its road-weighted queue aggregation, pressure normalization,
float32 conversion or clipping. Service labels must exclude censored intervals.

Budget: deterministic fixtures plus 128 random fixtures (seed903); zero SUMO runs,
zero fitted models. No historical heldout data read. Unit-test seeds901/902 are
regression only. No formal evaluation seeds assigned in this engineering gate.

Compare adapter values against actual LaneVehicleGenerator.generate,
World.get_pressure and CustomRewardGenerator._scheme_a invoked on metric fixtures.
Require absolute difference <=1e-5, including unequal road lane counts, negative
pressure, clipping and no clipping. Never substitute occupancy for stopped queue.
Only scheme_a base reward is authorized: agent stay bonus and training reward scale
are separate, not silently included. Online scoring remains blocked until actual
resolved configuration, bonus, scale and temporal aggregation are verified.

Labels: interval discharge is a nonnegative count measured at a movement crossing.
Label rate is count/duration only if green throughout, downstream unblocked,
upstream demand available throughout, crossing coverage complete, and all feature
timestamps <= interval start. Otherwise label is missing with explicit reasons.
Zero is valid only under full eligibility. Startup intervals are not censored just
for being startup; phase age belongs in causal features. No latent vType oracle.

Pass all reward and label tests; any discrepancy stops online integration and is
recorded as engineering failure. Passing authorizes preparing a separately frozen
live trace audit, not training or claims about control effectiveness. Live movement
crossing attribution, yellow transitions, mask observability and boundary arrivals
remain unverified. Preserve failures and all fixture seeds.
