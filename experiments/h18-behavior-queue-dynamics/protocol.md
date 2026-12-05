# H18: Behavior-conditioned Action-wise Queue Dynamics PPO

Status: new model design selected on 2026-09-05 after the user requested a
redesign. This is not a passing experimental result. H17 is untested beyond
smoke, not rejected. Its files and frozen hashes remain intact.

## Hypothesis and contribution boundary

H6 has small independent queue gains; H7-H9 do not show that arbitrary latent
conditioning provides robust control value. Their failures do not establish
that driving behavior is irrelevant. H17 aligns type counts with actions but
does not require its representation to predict an observable traffic outcome.

H18 tests whether behavior information improves **action-conditioned next-step
queue prediction**, and whether that extra predictive information improves
signal decisions. Behavior labels are not route-choice probabilities. The
model predicts aggregate net queue evolution, not separately identified causal
discharge, arrival, capacity, or car-following parameters.

Working name: BAQD-PPO (Behavior-conditioned Action-wise Queue Dynamics PPO).
This is a research candidate, not an established novel or optimal algorithm.

## Mechanism

At time t, for each intersection and each existing phase action a, a read-only
provider produces seven traffic features: total incoming vehicle count, total
incoming halting count, phase-served incoming count, phase-served halting count,
phase outgoing vehicle count, phase outgoing halting count, and whether a is
the current green phase. Counts are divided by 20, without clipping.

Four optional behavior features are Calm/Neutral/Aggressive proportions on
the phase-served incoming lanes and an observed indicator. Empty lanes use
zero behavior features. Type mapping is strict; unknown labels fail closed.
Unique lanes/vehicles are deduplicated before aggregation.

A shared 11 -> 32 -> 32 -> 1 MLP predicts a queue change, initialized with an
exactly zero output layer. With total queue Q_t / 20 as an offset,

    qhat(t+1 | a) = softplus(Q_t / 20 + delta_theta(features_t(a))).

Only the actually executed action receives the observed Q_(t+1) / 20 target.
Unexecuted alternatives never receive invented counterfactual labels. Labels
are collected after the environment step, stored separately from policy inputs,
and must have a strictly later simulation timestamp. No simulator future,
departure schedule, route lookahead, or test return is queried.

The existing H4 control-only PPO actor/critic remain the base. The actor adds
a bounded queue-forecast bias:

    logits(a) = base_logits(a) - 0.25 * tanh(qhat(a) - mean_a qhat(a)).

Biases are zero for actions with fewer than 16 accepted training targets. At
initialization every bias is exactly zero. Predictor outputs are detached from
policy gradients: the predictor learns traffic targets rather than manipulating
predictions to improve the PPO surrogate. The environment reward is unchanged.

For each completed pooled rollout, PPO updates its existing control parameters
with the predictor frozen. A separate Adam optimizer then fits chosen-action
next queues with SmoothL1 loss, four epochs, minibatch 64, learning rate 0.001,
gradient norm limit 1. Prediction errors are logged BEFORE this fitting step.
Predictor/support updates are accepted only if finite and if mean policy KL
on the same rollout states is at most 0.01; otherwise both predictor and
optimizer/support state are restored. This is a local update safeguard, not a
global performance or safety guarantee. No automatic threshold tuning occurs.

## Necessary comparisons

1. Shared-PPO-LC: unchanged control-only base, no new provider.
2. AQD-PPO: same forecast model and traffic features, all behavior features zero;
   it must not call vehicle.getTypeID. Nominal parameter count equals BAQD-PPO.
3. BAQD-PPO: traffic features plus aligned current vehicle-type proportions.
4. BAQD-PPO shuffled: identical model; deterministically permute observed labels
   across current incoming vehicles within an intersection/time snapshot. This
   preserves traffic state, sample count, and intersection-wide type multiset,
   while disrupting phase-local composition. It is NOT a global semantic label
   swap and does not edit vehicle dynamics. Log actual perturbation strength;
   if too few labels move between phases, this placebo is not informative.

Gains over the base alone do not establish behavior value. BAQD-PPO must also
beat the count-only predictor and the shuffled-label control. Prediction errors
from different on-policy state distributions cannot by themselves rank models;
a future predictive-validity gate must use a common held-out transition set.

## Inputs and invariants

- Network: changsha4x4_behavior_spatially_heterogeneous, existing controlled setup.
- Same typed route for every method: data/sumo/changsha4x4/heterogeneity_scenarios/
  spatially_heterogeneous.rou.xml.
- Route hash: EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3.
- OD, departures, path edges, demand=1.0, SUMO parameters and phase definitions
  unchanged. Synthetic vType labels are controlled upper-bound information,
  not calibrated real-driver observations or a deployable classifier.
- Existing Scheme A reward, PPO clipping, phase actions, and traffic metrics.
- No routing operations, behavior reward, Graph, or Confidence modules.
- Final testing must freeze model learning; episode-200 train metrics are not
  eligible final results. The known 7F extraction issue remains unresolved and
  bars reuse of its claims until a versioned repair is completed.

## This implementation stage

Unit/config/integration tests and at most four smoke runs, seed 351,
1 episode, 300 train/test steps, rollout 16, sequential execution. The shorter
rollout is solely to exercise optimizer transitions during smoke, not a formal
hyperparameter. Output filenames are isolated from H1-H17 and 7E/7F/7G.
No 50ep or 200ep batch is authorized by this file or the smoke launcher.

Future screening plan: seeds 351/352/353, four methods, 50ep, 3600 train/test
steps; future untouched confirmation: 361/362/363, 200ep. These are reserved,
not launched or automatically authorized. Formal analyzer and predictive
validity gates must be frozen before formal runs. No silent reuse of H17 seeds.

Future target remains >=10% mean paired queue reduction against the reproduced
strong PPO base, >=2/3 queue wins, and <=1% mean degradation in travel time,
delay and throughput. Behavioral attribution additionally requires positive
mean paired queue gain and >=2/3 wins against count-only and shuffled models.
Results below the target are retained, not relabeled as a success. The 10%
target is not a training loss, a model-selection loophole, or an acceptance rule
for any journal. Three seeds offer limited inference even if all win.

## Falsification and stopping

- If types do not improve prediction on common held-out transitions, do not
  attribute any controller gain to better behavior modeling.
- If count-only matches BAQD-PPO, the useful component is queue prediction or
  action-structured traffic input, not proven behavior information.
- If shuffled matches aligned labels with a nontrivial permutation, phase-local
  behavior alignment lacks supporting evidence.
- If forecast errors improve but queue does not, prediction value has not become
  control value; do not continue increasing model size until a desired number appears.
- Test leakage, invalid topology, label mismatch, nonfinite values, or changed
  routes blocks training. Fix implementation defects without changing hypotheses
  after observing effectiveness.
