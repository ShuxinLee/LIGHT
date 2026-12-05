# H32: Pareto-Advantage PPO with a behavior-informed training critic

Status: NEW HUMAN-AUTHORIZED CANDIDATE, not a final algorithm or traffic result.
Names: PA-PPO (matched neutral backbone), BH-PA-PPO (behavior-informed critic).

## Why this is a different hypothesis

B22/B23 make native PPO the strongest reproduced comparator in those candidate
sets, not a globally strongest or safety-qualified algorithm. Shared-PPO's
short-screen advantage disappeared in its 200ep confirmation. H29 produced
unsafe candidates and incomplete behavior evidence. H30's snapshot identity
prerequisite failed. H31's new reference teachers teleported before fitting;
that rejects its teacher prerequisite, not an untrained policy's efficacy.
None of these establishes that changing to another large network will help.

Three routes considered BEFORE H32 data:
1. Another actor-side behavior concatenation/gate: rejected; repeats the old
   mechanism without evidence that the actor needs that input.
2. Reference/oracle-assisted action values: rejected; failed reference safety
   and snapshot prerequisites would be inherited.
3. Direct two-cost policy learning plus a training-only informed critic:
   selected as one bounded hypothesis. No teacher, service table or oracle.

The hypothesis is NOT that reward misalignment has been proven to cause the old
failures. It is that explicit queue/delay policy gradients may improve their
joint control, and behavior information may reduce return estimation error.
Either proposition can fail independently.

## Model and information boundary

Keep a separate native-sized local actor at each of the 16 intersections:
physical observation -> 128 ReLU -> 128 ReLU -> four original phase logits.
No behavior is passed to the actor. Local critics have a separate 128/128
physical trunk and three outputs: native reward return, global stopped-queue
return, global signed speed-loss return. A zero-initialized 12-by-3 linear
training-only block takes four phase-aligned, centered style shares. Missing
or explicitly unavailable phase labels contribute exactly zero.

Neutral/BH/permutation have identical weights, actor architecture and nominal
parameter slots initially. Neutral disables the style block. Effective capacity
is not equal merely because slots match: same-capacity vehicle-label permutation
is mandatory. Permutation must operate on currently observed vehicle labels,
not on aggregate intersection rows or future vehicles. Current label availability
is retained. Phase membership must follow the audited current firstTLS intent;
it does not reveal the future executed turn.

Synthetic vType labels are PRIVILEGED_CONTROLLED_INPUT, not real driver
classification. The actor is behavior-blind at deployment. Any benefit would be
behavior-informed TRAINING/credit estimation, not online behavior-dependent
action selection. Do not market this candidate as an already behavior-aware
deployed controller.

## Objective (a disclosed change to the LEARNING objective)

Original SchemeA reward is not rewritten. Log its original per-tick float32
values and 20-tick mean. Queue and delay are separately recorded cost channels,
not hidden replacements for reward. PA and BH receive the SAME new cost loss.
Any benefit of that optimizer is a backbone benefit, not a behavior benefit.

Let c_Q be the mean of the 16 incoming stopped-vehicle SUMs (speed < .1 m/s).
Let c_D be the original signed lane-road-node speed loss. Broadcast the two
network costs to all 16 local learners for network-objective credit; retain
local native reward for its third critic head. Do not substitute local costs
and claim to optimize the network objective.

For each channel j compute on-policy vector GAE:
delta[t,j] = signal[t,j] + gamma*(1-terminal[t])*V_next[t,j] - V[t,j];
A[t,j] = delta[t,j] + gamma*lambda*(1-terminal[t])*A[t+1,j].
An artificial rollout cutoff bootstraps; a real simulation terminal does not.
Signed delay is never clipped or made nonnegative. Queue-return prediction uses
softplus; reward and delay heads are linear.

For costs use the conservative clipped surrogate
L_j = mean(max(r*A_j, clip(r,1-eps,1+eps)*A_j)).
Native reward monitor is L_R = -mean(min(r*A_R,clip(r)*A_R)).
Advantage arrays and old policy probabilities are frozen during each update.
GAE/approximate critics do not inherit an exact unbiased-gradient guarantee.

Compute full actor gradients g_Q,g_D across all 16 local actors; no shared
actor/graph is added. Unit-normalize each nonzero gradient solely for the
direction calculation. With a=g_Q/||g_Q||, b=g_D/||g_D||, set
w=clip((b.b-a.b)/||a-b||^2,0,1), d=w*a+(1-w)*b.
Identical vectors use w=.5. A zero cost gradient or no strict common descent
causes abstention, not a claim of progress. This is the exact two-vector
minimum-norm combination, not a Pareto-front population or coefficient search.

Adam may invalidate a raw common descent direction through momentum. Therefore
make ONE tentative step, check the ACTUAL parameter displacement against both
original gradients, recompute both cost surrogates, original reward surrogate,
entropy and categorical KL(old||new), and either commit or restore the complete
model plus both nonempty optimizer states. No multi-start/backtracking search.
The critic makes one supervised on-policy return-target step inside the same
transaction. No accepted transaction may increase either sampled cost surrogate
or native reward surrogate beyond numeric tolerance; entropy decrease and KL
are explicitly bounded. These are SAME-BATCH numerical guards, NOT physical
safety, an out-of-sample benefit, or guaranteed 10% improvement. Frequent
abstention/rejection is a registered failure signal, not an excuse to relax guards.

## Attribution and risks

Compare native PPO, MaxPressure, FixedTime, PA-PPO, BH-PA-PPO and identical-capacity
label-permuted BH. Native PPO keeps its 1024 rollout/settings. Physical inputs,
environment horizon/decisions and total simulator/optimizer budgets must be
registered separately; do not quietly weaken PPO to match prototype fixtures.
The prototype is not a complete traffic controller.

Required evidence sequence: source fixtures -> independently audited real
feature/native reward and genuine update smoke -> bounded matched control
screen -> fresh unchanged confirmation -> untouched formal validation.
Return prediction/gradient fixtures alone never authorize a control conclusion.
No old checkpoint/trajectory/heldout may become H32 fitting data.
Keep all seeds, unsafe arms, partials, censoring and negative results.

Final acceptance remains BOTH queue and signed approximate delay >=10% paired
mean gain against the strongest safety-qualified SAME-TOTAL-BUDGET baseline on
unselected formal seeds; BH must also beat matched neutral and permutation.
Travel-time degradation <=5%, throughput loss <=3%, zero collision/teleport/
illegal/short-yellow/route/type changes and across-seed uncertainty are mandatory.
Nonpositive baseline costs cannot produce percentage-gain PASS.
No global-optimum or publication-acceptance promise follows from this design.
