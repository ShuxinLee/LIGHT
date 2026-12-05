# B22 safety and congestion audit v1

Frozen after the matched-budget screen analysis returned no safety-eligible learned
candidate and before event-level teleport records were analyzed.

## Question

Are final-test teleport starts concentrated by method, time, driving profile, route
or congestion state, and can the existing logs identify their SUMO reason without
changing the zero-teleport winner gate?

## Inputs and scope

- Read the 24 immutable screen decisions, runtime files and final-test step logs.
- Read the frozen route/vType file only to map vehicle ID to departure, profile and
  route edges.
- Do not run SUMO, train a model, alter a checkpoint, or change any metric.
- Preserve every seed and every teleport event.

## Outputs

Report one row per teleport start and one summary row per run, including both event
count and unique-vehicle count, unique-vehicle fraction, first/last event time,
event-step count, vehicle profile, route
origin/destination, route length, stopped vehicles and lane-density summaries at
the event. Report method-level totals and paired context.

The existing log has no explicit SUMO teleport reason because warning output was
disabled in the frozen simulation configuration. The audit must label the reason
`UNAVAILABLE_IN_EXISTING_LOG` unless an explicit reason is found; it must not infer
`wrong lane`, `yield`, `jam`, or another cause from counts alone.

## Decision

- If existing logs contain explicit and consistent causes, design only the bounded
  correction indicated by those causes.
- If causes are unavailable, freeze a checkpoint-only diagnostic replay for
  Shared-PPO-LC, PPO, MaxPressure and FixedTime before execution. Use no training,
  the same OD/departures/routes/actions/rewards and a separate output directory.
- The screen remains non-confirmatory. No method is promoted by this audit.

## Engineering amendment before completed output

The first parser execution stopped on DQN seed1111 because it compared 489 unique
vehicles with 493 start events. No audit result was accepted. The corrected parser
retains both quantities and checks the event count against the frozen decision;
only unique vehicles form the departed-vehicle fraction. This clarifies logging
semantics and does not change an eligibility rule or discard an event.
