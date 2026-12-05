# H32B1 source-only native interface and on-policy rollout protocol

Software work follows H32A; no simulation, traffic fitting or old batch retry.
This registration authorizes only source fixtures and their independent review.
Fixed software seed32105, CPU/one torch thread, timeout240s, original128/128 actors,
1024 rollout,64 minibatch,4epochs,gamma.99,lambda.95,Adam3e-4,value_coef.5,
clip.2 and H32A sampled transaction bounds. No coefficient/model/seed selection.

## Problems to test, not assumed traffic results

Native LaneVehicleGenerator and PPOAgent._build_feature determine each local
physical dimension and order. Do not assume H32A fixture dimension12 is real;
do not pad or average incoming lanes. Support an explicit per-node dimension
list,16 independent local actors and four original phase logits.
Read current vehicle/type/firstTLS from the already source-audited collector,
never future departures, route continuation, grid-proportion fabricated labels
or old trajectory records. Encode current phase shares with an explicit
all-attributed-vehicles-known mask. Missing labels give exactzero value input.
Permutation applies once to all CURRENT available vehicle labels before phase
aggregation, retains missing positions/current multiset and is cached for the
next observation; not a reshuffle between next-value and next-action evaluation.

Direct incoming stopped counts(speed<.1) reconstruct queue. Preserve road/lane/
node signed speed-loss means and the original float32 native reward. Twenty
ticks are complete and causal, mean16 queue/delay costs are broadcast to16
local return heads; SchemeA local reward is not replaced. Record censoring.

## Boundaries and fitting

A real terminated MDP transition has zero value bootstrap. A time-limit
truncation bootstraps its captured final observation, but neither boundary lets
GAE flow into the reset episode. The final partial rollout also bootstraps.
Retaining a1024 buffer across episodes is permitted, retaining GAE across resets
is not. Add a NEW external PPO subclass that overrides only reset-aware GAE/
boundary bookkeeping while inheriting the original native train() optimizer.
Disclose this baseline wrapper; do not modify the original agent/world/trainer
or claim raw historical PPO runs used the correction. Same boundary semantics
must apply to native PPO and PA/BH/permutation in later H32 comparisons.

On-policy buffer clones all tensors, actions/log probabilities/current values,
next features/values, native signals, clock, episode and frozen model SHA.
Continuous observations and values must match the preceding captured endpoint;
weights cannot change inside a buffer. Cross-episode changes require a recorded
terminated/truncated endpoint. No replay/off-policy recovery. Buffer size1024
is not reduced for the native comparator. No terminal partial flush silently
changes the training budget. Evaluation records no transitions or updates.

Compute exact segmented three-channel GAE using the existing frozen primitive;
normalize advantages per node/channel over the full rollout with native std
formula and keep targets detached/frozen. Supervised critic loss is .5*MSE over
three original-unit channels, no fitted scale or negative-delay clipping.
Each of4 epochs uses one fixed-generator shuffle of1024 decision rows,64-row
minibatches. All16 actors participate in each joint cost-gradient transaction.
Every attempt, abstention, accepted update, rejection and optimizer rollback
counts toward reported compute. Don't report64 attempts as64 committed updates.

## Initialization and comparator

Native PPO weights from NEW initialization only may initialize the candidate's
physical actor and critic trunk/native reward head; copy tensors exactly and
zero-init style head. Do not read old trained checkpoints. Neutral/BH/permutation
initial bytes must be identical, although nominal/effective capacity differ.
Native PPO original train() remains1024/64/4epochs,entropy.01,value.5. Candidate
actor learning has the disclosed two-cost objective, not native entropy loss.

## Source evidence gates

Before fixtures hash this protocol/settings, new helper/tests/check/review and
all protected H32A files. Software receipt must preserve failures and use new
exclusive output. Test ragged native dimensions, source feature and actor-logit
copy parity, terminal/truncation/reset isolation, frozen observation/value/SHA
continuity, current-label permutation/missingness, network-cost broadcasting,
complete20tick and signed metrics, on-policy true updates and eval freeze.
Run a source-only1024-row original PPO train-path fixture with a nonempty native
optimizer; it is NOT a traffic run. Independently rebuild GAE/targets with
explicit sums and read source receipts for targets, update attempts and weights.
All assertions/checks and protected SHA must pass, with no source edits after
registration. Tests passing does not prove live mapping or physical safety.

PASS allows implementing and separately preregistering H32B2 actual causal
runtime probe32101; current seeds32101/32102 and all control screen/confirmation/
formal remain UNREAD/UNAUTHORIZED. No traffic budget exists in this protocol.
Any simulation needs its own actual harness/config/input/library freeze and
unique WSL-local output, claims, locks, safety/stop and independent raw audit.
