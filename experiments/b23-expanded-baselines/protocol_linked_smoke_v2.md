# B23 linked multi-agent smoke v2

Frozen on 2026-09-16 after v1 postmortem. V1 generated unique model names. The
trainer links multi-agent implementations by the resolved `model.name`, so those
aliases prevented MAPPO, MA2C and MADDPG from executing `link_agents()`. MAPPO and
MA2C used local fallback updates; MADDPG also inherited an update interval of
10000 and made no update in the ten-episode diagnostic. Those artifacts are kept
as configuration-failure evidence and do not evaluate the intended algorithms.

## Hypothesis and scope

With unique command/output aliases but native resolved model names, all three
implementations call `link_agents()` once per each of 16 agents, retain exactly
four actions per intersection, and perform real linked-policy optimizer updates.

- MAPPO, MA2C, MADDPG; fresh seed 1203.
- One 1200 s training episode plus one 1200 s final test.
- Smoke-only batch and update interval 32, buffer 256.
- Same repaired S4 network and route file; hashes frozen.
- Fixed OD/departures/route paths; signal phase only; native `scheme_a` reward.
- Behavior modules and all route-control mechanisms disabled.
- Three parallel processes; no efficacy ranking.

## Gates

Each method must exit normally, report 16 link calls with 16 linked agents, expose
16 by 4 actions, execute 2400 world steps, change parameters through at least one
optimizer step, provide finite final metrics, preserve all frozen hashes and show
no harmful error. Collision and final-test teleport counts are recorded but are
not used to rank one-episode policies. Mature-policy safety remains mandatory in
later matched training and independent confirmation.

Only linked candidates passing every engineering gate may enter the separately
frozen 50-episode paired screen. No reward/action/route changes are permitted.

