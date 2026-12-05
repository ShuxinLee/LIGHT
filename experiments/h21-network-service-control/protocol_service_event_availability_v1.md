# H21 controlled behavior service-event availability audit v1

Registered before implementation and execution. This audit uses only the existing
training trajectories 907 and 908. Seed 909 is not read, fitted, scored or used to
choose thresholds. B28 seeds 1311-1313 and retired H20 seeds 841-843 are excluded.

## Hypothesis

The controlled synthetic Calm/Neutral/Aggressive vehicle profiles produce a
measurable, causally aligned difference in queued movement discharge: aggressive
vehicles should have shorter startup lost time and shorter queued-discharge
headway than calm vehicles after controlling by movement through within-movement
comparisons. If these service events are unavailable or the ordering is not
repeatable across both training seeds, another history model is not justified.

## Frozen data and boundaries

- Read only `residual_trace_v1/{907,908}/capture.jsonl`,
  `movement_trace.jsonl`, and `trace_audit.json`.
- Read the repaired S4 network and the fixed spatially heterogeneous route/vType
  file only for lane length, movement topology and controlled type lookup.
- No simulator run, model fit, policy update, route change, reward change or action
  change is permitted.
- The controlled vTypes are synthetic oracle profiles, not field-calibrated driver
  classes. The result cannot establish deployable behavior recognition value.

## Frozen event definitions

Time resolution is 0.5 s. A movement is `(intersection, link_index, incoming,
outgoing)`. Green means the controlled-link character is `G` or `g`.

1. A green episode is one uninterrupted green run for a movement.
2. A queued-near-stop observation requires the vehicle to be on the movement's
   incoming lane, within 80 m of the lane end, and at speed at most 0.1 m/s.
3. Startup lost time is measured only for the first confirmed crossing in a green
   episode when that crossing vehicle has a queued-near-stop observation within
   the five seconds ending at green onset. It equals crossing end time minus green
   onset and must lie in [0.5, 10.0] s.
4. Queued-discharge headway is the end-time difference between consecutive
   confirmed crossings in the same green episode. The later vehicle must have a
   queued-near-stop observation during the five seconds before its crossing, and
   the headway must lie in [0.5, 5.0] s.
5. The event label is the crossing vehicle's route-file vType. Unknown or duplicate
   vehicle/type linkage fails integrity. Only timestamps at or before crossing
   start may establish eligibility.

## Frozen availability gate

For each seed and each of Calm, Neutral and Aggressive:

- at least 15 startup events;
- at least 30 queued-discharge headway events.

Across each seed, all 16 intersections must contribute at least one retained event.
For within-movement comparison, each seed must contain at least eight startup
movement strata and sixteen headway movement strata with at least three Calm and
three Aggressive events in the stratum.

## Frozen mechanism gate

For each seed separately:

- pooled median aggressive startup lost time is at least 5% below Calm;
- pooled median aggressive headway is at least 5% below Calm;
- aggressive has a lower median than Calm in at least 55% of eligible startup
  movement strata and at least 55% of eligible headway movement strata.

All integrity and availability checks and all four mechanism checks must pass on
both seeds. Report Neutral descriptively; it is not used to rescue a failed gate.

## Decision

- Pass: authorize only a separately preregistered fresh-seed service-aware
  controller action-relevance audit. No PPO or BS-NPC training is authorized.
- Fail: close the H21 observation-history/service-event behavior family. Do not
  tune thresholds, event windows, features or model architecture on these traces.

The independent formal acceptance criterion remains at least 10% improvement in
both queue and the current dimensionless lane speed-loss delay against a matched
strong baseline. This audit cannot satisfy that criterion by itself.
