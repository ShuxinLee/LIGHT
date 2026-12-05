# H32B3 actual bounded update probe, v1

This registration supersedes the PLAN_ONLY document for this engineering stage
ONLY after its actual source tests and independent source review pass and all
actual runtime/input/library/initialization hashes are frozen BEFORE traffic.
It does not authorize a50/200ep screen, confirmation or formal test.

Hypothesis: external native PPO and PA/BH/permutation interfaces can each collect
one true1024-round on-policy buffer with explicit episode reset boundaries,
execute their frozen optimization path, and finish a short frozen greedy test
without native physical safety or arithmetic errors. This is not efficacy.

Fresh32102 ONLY. Four arms native_ppo/pa/bh/permutation, all16, CPU/one thread,
max2 independent processes; six1800s training episodes then300s evaluation.
Per-arm maximum22200ticks/1080training+30eval decisions; batch maximum88800ticks.
Exactly one1024 optimization round,4epochs64batches; remaining56training rows
remain recorded, not flushed or trained. Native PPO64steps/node/optimizer;
candidate64GLOBAL attempts, commits/abstentions/rejections separately recorded.
Environment, optimizer, forward, gradient, guard/observer calls and wall time
counted. Equal traffic episodes do not assert equal total compute budget.

Use unchanged H32A/B1 losses/settings. Native PPO original1024/128/128/64/4
optimizer loop, explicit external reset-aware GAE wrapper, no weakened baseline.
PA/BH/permutation common initialization byte-identical, native actor/trunk/reward
head copies checked; actualD16 required. Additional recording wrappers only
observe calls/targets/counters, no alternative action/loss/optimizer decisions.
Per-step observer explicitly rebuilds tentative losses/KL/actual-gradient dots;
noncommits require fullmodel/BOTH optimizer hashes restored, including nonempty
states. All observations/targets/permutations frozen at their actual time.

Seeded on-policy categorical sampling, not uniform random warmup. World reset
refreshes native generators but retains weights/buffer; terminal=false and
truncated=true at actual time limits. GAE cuts at each reset and bootstraps
captured endpoint values. Same frame/permutation cached once. After1024update,
future values use new weights; evaluation takes greedy physical actor only,
with buffers/optimizers/model hashes unchanged. No32101or old traffic fitting,
teacher/BC/oracle/replay/branch/save-load or future demand/route features.

Fixed input network/OD/departures/route paths/vTypes/demand1/native reward and
native4phase. Strict native3s yellow. Zero collision/teleport/illegal/short-yellow/
route-type changes are necessary. Stop each arm at its FIRST violation and
preserve offending raw tick and partial files. No deleted seed, replacement,
guard tuning or rerun of eliminated arms. Pre-update safety failure is scoped
to the untrained initialization engineering gate, not eventual policy efficacy.

Queue mean16nodes incoming stopped SUM(speed<.1), not per-lane. Delay original
signed dimensionless lane-road-node speed loss, not seconds; negatives retained.
SchemeA float32 per-tick and20tick mean unchanged; reward is not ranked. Preserve
completed-only TT/arrivals/unfinished IDs and all censoring per episode.

Stream gzip tick/frame/interval/update records; never accumulate full ticks or
vehicle routes as features. Unique WSL-local per-arm output and global exclusive
controller lock, atomically claim only PENDING, skip completed, refuse stale
recovery without versioned evidence. Sync SHA once; preserve all source failures.
Source gates frozen before tests, actual input/config/library/NEW UNTRAINED
initialization SHA before child claim. Independent auditor streams raw reward/
queue/delay/clock/phase/routes/types/features/labels/targets and update receipts;
partial streams remain auditable without inventing missing targets or eval.

PASS requires all four complete, at least one genuinely committed candidate
transaction/nonempty optimizers in EACH candidate, exact native64steps, one
actual full rollout,56residual rows, safe frozen eval and all registered hash/
arithmetic/coverage gates. Failures do NOT authorize control screening. A bounded
engineering/safety failure closes this registration; retain all records, then
stop/report if no independently evidenced successor. No final10%/optimality
claim, Word/PDF or change to old gates.
