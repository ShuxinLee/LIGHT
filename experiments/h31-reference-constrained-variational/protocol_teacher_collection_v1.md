# H31B3 fresh teacher collection and passive supervised warmstart

## Hypothesis and boundary

Fresh continuous neutral N-MPC trajectories can supply causal current features,
native interval signals and reference-action labels for an auditable small
policy/critic warmstart. This is engineering/data support, NOT a claim of
behavior efficacy, validated unobserved actions, student safety or control gain.
H31B1/B2 are completed prerequisites; never rerun their simulation or large audit.
No snapshot/branch/oracle, old dataset, retired/confirmation/formal seed used.

## Actual prospective collection settings

Exactly seeds31101 and31102, each1800s,step.5,20ticks per10s decision,
3600ticks/180decisions/all16 original4phases. Unchanged neutral N-MPC reference
and planner constants. Fixed input OD/depart/route/vTypes/demand1.0 and original
SchemeA reward; signal only. Maximum2 independent workers, each wall limit900s.
All branch/teacher simulation counted:7200ticks/3600s total, no hidden oracle.
Unique WSL-local status/log/output per seed, root controller flock/atomic claim,
SHA input/output sync, exclusive registration before fixtures and traffic.

Log current raw features before and after each interval, chosen reference
actions/context, every native tick and signed per-node[r,q,d] interval means,
terminal flag, completed/unfinished trips and all failures. Route/type receipts
use actual full edges when an ID is first seen and actual route SHA/type each
tick; route/OD XML is audit input, NEVER policy/behavior feature. Per-tick queue
is incoming stopped SUM(speed<.1) per node, thenmean16; delay remains signed
lane-road-node speed loss, not seconds/car. SchemeA actual native float32 reward
and mean20tick targets stay unchanged. No original agent/world/trainer edit.

## Necessary collection/independent reconstruction gates

Each seed must finish3600ticks/180intervals/16nodes, firstTLS intent coverage
>=.90, feature reconstruction error<=1e-6, native signal error<=1e-7 and ZERO
collision/teleport/illegal/short-yellow/phaseclock/route/type/hash error.
Audit raw clocks and both endpoint features, all assignments/labels, actual
interval sums, trajectory continuity, first-route/full-hash receipts, terminal,
finished and unfinished trip accounting. Preserve signed negative delays.
No seed removal or rerun of a failed necessary-safety candidate. Per-node/action
counts, nonempty-phase support and exclusions are reported, not global-count
certification of state-conditional unseen-action return estimates.

If either run fails necessary gates, stop and retain both completed/partial
records, do NOT fit. Both passing permits the single frozen PASSIVE fit below.

## Single frozen teacher-only warmstart

Training data only from these TWO new references, total5760 node intervals.
Finite reference Monte Carlo return labels `G_t = signal_t + .99*G_(t+1)`,
terminalG=0. They estimate the reference's observed action returns, NOT the
student policy or counterfactual unobserved actions. The expected-next-policy
helper is source-tested separately; no unsupported E-step is allowed.

Three432-parameter arms: neutral,R-style,BH-style-label-permutation. Common
initialization seed31003 and byte-equal model/initial outputs; neutral style
disabled, true style uses current synthetic labels. Permutation seed31004:
at EACH CURRENT whole-network snapshot shuffle labels among sorted currently
observed known vehicle IDs, preserving current label counts and availability.
Rebuild only style shares, NEVER physical observations/routes/vTypes. No global
class renaming, future labels, time-shift/future observation, fitted permutation
or test-seed tuning. Same procedure defined prospectively for future live arms.

Positive return scales `max(1,mean(abs(referenceMC)))` per3channels computed
ONCE from both NEW training references, stored/hash frozen before optimizers.
Critic output = same signed model head times fixed scales; loss divides both
prediction and native target by those scales. No metric/reward transformation.
Reference cost bounds = mean native queue/delay MC returns over training rows,
stored once; signed delay bound allowed. These are sampled reference budgets,
not physical certificates and not authorized for unsupported E-step targets.

Exactly100epochs,batch256,Adam lr.001 separately for actor/critic, no weight
decay, deterministic minibatch permutation seed31003+epoch shared across arms,
CPU1torch thread. One pass through data per epoch including last partial batch.
Passive fit wall limit900s; exceeding it preserves partial output and stops,
without a second fit. Adam betas(.9,.999),epsilon1e-8. The signed queue head is
nonnegative; reward/delay stay signed in their original return units. All fit
data/scales/bounds are additionally hashed before creating optimizers.
Actor cross-entropy native reference action; critic MSE on ONLY taken action
normalized native3returns. No max backup/unobserved-action supervision. Each
arm2300 actor and2300 critic steps when all5760 rows present; no early stopping,
selection of best epoch, multiple fits or hyperparameter sweep. Use final only.

Necessary warmstart-engineering gate: all updates/weights/Adam state finite,
each arm initial-to-final supervised actor and critic loss strictly decreases,
initial common bytes/output parity, nominal432, expected update count and
original targets/scales/budgets independently reconstruct. Report train-only
accuracy, native/normalized per-action errors, support gaps. Training-fit error
does NOT validate critic support or student safety; no90% accuracy/safety claim.
Failure closes this registered warmstart, not a rerun/hyperparameter adjustment.

## Further authorization

No student31103 deployment, screen31201-03/31301-03, confirmation or formal
authorized here. PASS only permits separate concrete registration of real-update
student smoke and action-return support validation. Full H31B learner gate has
NOT passed. Final dual10%/behavior increments still require independent formal
against strongest safe same-total-budget controls; teacher/fit costs must count.
No Word/PDF, invented values or optimality assertion.
