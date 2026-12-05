# H29E Bounded Matched-Budget Backbone and Behavior Screen

Registered prospectively after H29D five-arm preflight passed416 independent
engineering checks, before screen implementation, new simulation or metrics.
H29D/H29C metrics are not used to choose coefficients or architecture. No old
1810/1811/1812 trajectory/checkpoint is reused for training or selection.

## Question and Frozen Inputs

Does the2222-parameter movement-competitive DDQN provide control improvement,
and does its matched behavior-conditioned arm add reproducible incremental value?
Separate backbone and behavior effects. No startup/headway fitting or new layers.
Full16-node repaired Changsha network, same spatially_heterogeneous synthetic
route/vTypes, demand1.0, original OD/departure schedule/path/action4/phases,
dt0.5s/control20ticks/strict3s yellow. Only signal control. Current first TLS
intention is shared, not future executed-turn truth. Style labels are privileged
controlled synthetic input; absent labels are zero, not imputed from grid ratios.

## Split, Budget and Comparators

-Train1821/1822/1823; paired endpoint evaluation1921/1922/1923 respectively.
 These fresh seeds have not supplied tuning or selection data. Evaluation
 changes only SUMO seed through separately frozen train/eval XML commands.
 All input/net/route/type files immutable; no mid-run tuning.
-PPO/APC-DDQN/BH-APC-DDQN each50 episodes x1800 simulation seconds,
 then ONE greedy1800s test at endpoint.3600 ticks/180 decisions per episode.
 This is a short half-hour screen, not full3600s formal control acceptance.
-MaxPressure and neutral N-MPC are stateless: one1800s test on each192x seed,
 no meaningless repeated training or checkpoints. Total15 new child runs.
-Native PPO original128/128 actor/critic, LR.0003,gamma.99,GAE.95,clip.2,
 epochs4,batch64,rollout1024,entropy.01,value.5,gradclip.5,learning_start0.
 Preserve native buffer across resets and done=False time horizon semantics;
 record this limitation rather than alter the baseline to favor the candidate.
-Both Q arms unchanged2222 parameters and identical initial Q. LR.001,
 gamma.99,replay10000,batch32,warmup64,update16,node-transitions,target256,
 gradclip5,Huber. Exploration1.0->.1 over57600 node-transitions (20 of50 episodes),
 fixed here once for long budget; not tuned from smoke/control outcomes.
 Expected144000 transitions and8997 optimizer steps per Q arm.
-Native PPO expects9000 transitions PER intersection; eight1024-sample rollout
 updates per node,808 buffered endpoint samples,64 optimizer steps per network
 per full rollout. Those are different algorithm-native optimization counts,
 not unequal simulation budgets. No PPO rollout reduction.
-Native MP t_min10/ties unchanged; neutral N-MPC original neutral2.6/.9 constants,
 snapshot(False), original one-coordinate sweep, no service research reopened.
-Maximum2CPU-process workers; native PPO retains its native CUDA selection.
 Environmental budgets, not identical model sizes or wall times, are matched.
 Per child timeout21600s; any timeout retains full logs and requires audit.

## Reward, Evaluation and Raw Records

Unchanged Scheme A from native generators at EVERY tick,20tick mean target,
reward_scale1/stay_bonus0. Reward not a performance ranking metric. Shared queue
is mean incoming actual stopped vehicles(speed<.1m/s) per node. Delay is mean
road/lane speed-loss fraction, dimensionless, NOT seconds/vehicle. Travel time
uses actual depart-to-arrival for arrived vehicles only; throughput=arrivals.
Report unfinished vehicles and horizon-censoring limitation, do not infer
unlogged waiting time/stops or promise dual10% from this short screen.

Compressed raw logs retain all per-tick physical lane speeds/halting/counts,
reward road components, states/clocks, arrivals/departures, collisions/teleports.
Actual route/type checks performed each tick; matching path/type identities
stored at each first observation plus any change, checked against fixed XML.
Policy never receives full route/departure data. Features/label attribution
stored on all evaluation decisions and first two decisions of each training
episode; this explicitly limits exhaustive training-feature reconstruction.
All decision actions/mean targets/update counts recorded. No best-checkpoint
selection or repeated endpoint evaluations; failed seeds retained.

Before launch, software verifies native multi-episode PPO cadence, Q reset/eval
freeze, registered train/eval config schedule, metrics/reward audit fixtures and
all previous tests. Freeze actual settings/sources/libraries/run names/log paths/
output paths and hashes. Global controller mutual exclusion, atomic per-run
claim; skip COMPLETED, never reclaim FAILED/RUNNING without evidence and version.
Do not modify already frozen H29D sources/tests. Its failed invocation and all
older negative evidence are preserved. New screen has separate code/output.

## Predefined Analysis and Gates

Independent audit must reconstruct all logged tick reward/mean targets,
stopped queue/delay/arrival metrics, phase transitions/safety and source hashes;
verify50 training episodes, single fresh endpoint test, true updates, same Q
initialization, unchanged frozen evaluation weights. Intent>=95%, known labels
>=90% for available evaluation vehicles; report exclusions, never drop seeds.
Engineering FAIL means no performance promotion, only evidenced local recovery.

Compare seeds paired. Mean/sample-SD on allthree, no p-value claim, no seed removal.
Gate percentages are the mean of the THREE paired per-seed percentages, not
the ratio of aggregate means; report both if they differ. Denominator zero or
unavailable guardrail metrics means the gate cannot pass, not invented values.
External strongest SAFE baseline among PPO/MP/neutral N-MPC is selected by
equal-weight mean ranks of queue and delay within this screen; ties use travel
time(lower), then throughput(higher), then fixed PPO/MP/N-MPC order. Unsafe
methods are transparently disqualified as entire arms, not by deleting seeds.
Report both single-metric ranks and all pairwise differences, not only winner.

Backbone diagnostic gate: APC vs strongest external baseline has >=2% mean
improvement in BOTH queue/delay, positive paired improvement in at least2/3
seeds for each, mean travel-time degradation<=5% and throughput loss<=3%.
This is a short-screen diagnostic, not final10% acceptance or optimality.

Behavior candidate advancement requires BH vs strongest external baseline
meets the SAME two2%/two-seed/guardrail conditions, AND BH vs capacity/input/
initialization-matched APC has >=1% mean improvement in BOTH queue/delay with
positive paired improvement in at least2/3 seeds for each and SAME guardrails.
All three seeds must be safety qualified, no collision/teleport/illegal or
short-yellow action/route/type error. Failing the behavior-increment gate does
not turn a skeleton improvement into behavior evidence. No threshold retuning.

PASS authorizes only a SEPARATELY REGISTERED unchanged50ep fresh confirmation
on train1841-1843/test1941-1943. These are reserved unread until that stage.
Final independent200ep train1851-1855/test1951-1955 stays unread and unauthorized.
Final dual10% must be against strongest safe same-budget baseline INCLUDING
matched no-behavior APC, plus safety and travel-time/throughput/cross-seed audit.
It is not forced or guaranteed. Old formal1701-1705 remain unread.

Method FAIL closes H29E v1 and this registered candidate direction, preserves
all seeds and negative findings. No rescue via tuning heldouts, architecture
blind sweep, new module complexity or automatic200ep extension. If no new
independent evidence supports another bounded hypothesis, issue full negative
report and pause the same automation. No Word/PDF/manuscript performance claim.
