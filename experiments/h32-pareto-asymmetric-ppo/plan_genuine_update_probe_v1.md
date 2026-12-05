# H32B3 bounded real-update implementation plan

PLAN ONLY: source harness/config/hash registration is still pending. Do not
launch from this file. H32B1 software and H32B2 fresh32101 mapping gates PASS.
No old batch or seed is reopened;32101 records cannot be fitting data.

Implement four paired engineering arms on fresh32102: native PPO with the
explicit reset-aware boundary wrapper, neutral PA, BH and same-capacity current
label permutation. Identical new native actor initialization and physical
observations, original reward/routes/vTypes/four-phase clocks. Candidate common
full weights identical. CPU/one thread; future registered controller max2.

Proposed FIXED engineering budget per arm:6 continuous training episodes of
1800s, then one300s greedy no-update evaluation. Action20*.5=10s. Total1080
training decisions; exactly ONE1024-rollout optimization round,4epochs64-row
minibatches;56 remaining rows recorded and NOT silently flushed. Native PPO
preserves1024/64/4epochs/entropy.01/value.5. Each of16 native optimizers takes64
steps; candidate64 global transaction attempts must distinguish actual commits,
rejections and abstention. Count all guard/gradient/forward evaluations and
real wall time; equal episode budget is NOT a claim of identical compute cost.
No long random warmup; use actual stochastic on-policy categorical sampling.
No teacher/BC, safety oracle, data replay, simulator branches or snapshot load.

After each actual time-limit episode call world.reset and refresh native
generators without changing learned weights. Keep the1024 buffer across episodes
but cut GAE at every explicit reset; bootstrap from captured final observation.
Cache CURRENT vehicle label permutations once per captured frame; save current
and next physical/style/value/SHA before any optimizer mutation. After a full
rollout update, recompute subsequent values with the new frozen weights.

Before simulation separately freeze actual harness/tests/auditor/model/config/
input/library hashes, exact6episode budget, untrained initialization SHA and
unique WSL-local per-arm logs/atomic claims/controller lock. Stream/compress raw
ticks and interval/rollout/update receipts rather than loading an entire long
trajectory into memory; synchronize outputs with SHA parity.

Independently reconstruct native SchemeA and global queue/signed delay from raw
ticks, all1024 actual targets and boundary masks, source physical/style/intent
and missingness/permutation support, true optimizer counts and full rollback,
initial matching bytes, eval weights/buffers/optimizers frozen, phase/route/type
clocks and every seed/failure. Original signed delay is not clipped. Retain
completed/unfinished travel-time censoring; no reward or short-smoke ranking.

Necessary engineering gate: complete each registered arm, genuine nonempty
optimizer update with at least one committed candidate transaction, zero
collision/teleport/illegal/short-yellow/route/type error, exact causal cache and
all registered arithmetic/hash checks PASS. First safety violation stops its
arm and preserves the offending raw tick. Any pre-update unsafe trajectory
only refutes this initialization/engineering gate, not an untrained method's
unknown eventual efficacy. Do not relax guards, shorten rollout, drop a seed or
rerun an eliminated arm to obtain PASS. A partial/incomplete arm cannot pass.

ONLY complete H32B3 engineering PASS permits registering bounded50ep screen
32201-03/32301-03 with native PPO/MP/FixedTime/PA/BH/permutation and exact total
simulation/optimization/guard budgets. This plan authorizes neither screen nor
confirmation/formal and does not change any existing control-benefit gate.
