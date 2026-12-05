# H32A frozen source-only protocol

Human authorization: 2026-10-08 request to redesign the algorithm.
Scope: numerical/model software only, ZERO SUMO ticks and ZERO traffic fitting.
H24-H31/B24-B28 closed batches remain closed and all old seeds/results preserved.

Before tests: hash this design/literature/protocol/settings, new source, test
and independent review, original agent/world/trainer and prior registered
source/input hashes. Record Python/numpy/torch versions and library hashes.
New output directory must not exist; all JSON receipts use exclusive creation.
Run once with settings software_seed32100, one torch thread, CPU, timeout180s.
No seed search, same tests/settings on a versioned local recovery only after
classifying a demonstrated software failure. Never overwrite failed artifacts.

Fixed prototype: physical_dim12 (FIXTURE dimension, not asserted native runtime
dimension), hidden128/128, 16 independent local models, four original actions,
style4x3, three value heads; gamma.99, lambda.95, clip.2, Adam3e-4, grad clip.5,
KL(old||new)<=.02, entropy drop<=.01, numeric tolerance1e-7, strict common-direction
dot tolerance1e-10. Native reward is unchanged, candidate policy objective is
explicitly different. Full-model/both-optimizer rollback required.

Required fixture groups: network/phase shape; common-weight/initial-output parity;
actor label independence; critic label dependence; exact missing fallback;
signed delay; terminal versus truncation bootstrap; detached targets/advantages;
cost/reward clipped-surrogate arithmetic; exact two-gradient solution;
scale/opposition/zero/nonfinite directions; actual updates; momentum rejection;
KL/reward/cost/entropy rejection and full nonempty optimizer rollback;
current-vehicle label permutation; optimizer parameter ownership.

Independent review must rebuild GAE by explicit discounted sums and two-vector
minimization via an independently generated dense 1D grid, verify original
protected hashes and raw successful/rejected transaction arithmetic. Do not
call the production gradient helper as the arithmetic oracle. Software PASS
requires all fixtures and every independently enumerated check pass.
No minimum number of tests is substituted for coverage or real control evidence.

PASS authorizes implementation/registration of H32B only. It DOES NOT authorize
traffic, long training, confirmation/formal, new parameter tuning or old audits.
A later actual runtime smoke requires its own pre-data freeze and genuine update
path. A prototype-only success cannot be represented as completed PPO integration.
