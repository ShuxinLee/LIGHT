# H28: shared first-discharge latency, minimal style-headway prefix count test

Registered2026-10-04 after completed H27 descriptive identification and before
new H28 code, simulation, calibration or holdout access. H27 identification
coverage FAILED: only5/0/2 homogeneous six-vehicle prefixes across styles. This
protocol does not relax that gate or fit style-specific fluid startup losses.
It asks a different bounded predictive question about initially stopped queue
vehicles. No new neural module,controller architecture or PPO training.

## Falsifiable question and models

At the actual post-command green application time,can three follower-style
headways predict the number of initially queued vehicles crossing before the
next known controller decision better than one common headway,with exactly the
same common first-crossing latency? A favorable result is not a control gain.

Pooled predictor has two scalars:common first latency tau and common headway h.
Behavior predictor has four scalars:the identical common tau,plus h_c,h_n,h_a.
Both use the same current front-to-back initial stopped queue,its vehicle IDs,
positions and actual existing synthetic type annotations. No grid-time features,
behavior graph,confidence,gate,additional objective or future arrivals/routes.

`t_1=t_g+tau`;`t_k=t_1+sum_{j=2..k}h(type_j)`.
Count is the number of these scheduled initial-prefix crossings within the
registered window,limited naturally by the observed initial queue length.
The pooled version uses the same h for every type. Setting all three style
headways to pooled h must reproduce the pooled prediction exactly in unit tests.
Do not substitute tau for a fluid ell,fit ell,clip an inferred negative ell or
install these numbers in the acting neutral model. This is a standalone shadow
count predictor,not a rollout/control-model replacement.

## Budget, seeds and immutability

- Engineering smoke1670/300s only;minimum one complete known green window.
- After engineering passes,calibration1671/1672,1800s each,neutral N-MPC acts.
- Fit exactly once using only these calibration traces;freeze JSON profile and
  SHA256 before preparing or launching holdout trajectories.
- Holdout1673/1674,1800s each,neutral N-MPC acts unchanged. No metric-driven
  refit,alternate window,rank,estimator,feature,seed or model selection.
- Maximum2workers,1800wallseconds/run. Shared short capacity<15% defers new
  implementation/launch;already healthy local jobs continue. Unique logs/outputs,
  atomic claims,controller lock,hash freezing,skipcompleted. No blind retries.
- H25/H26 heldouts1611/1612/1633/1634 permanently retired. H27 seeds1640-1642
  are descriptive identification evidence only,not H28 fit or test data. Final
  1701-1705 unread. Earlier B24-B28 remain closed/not rerun.

Keep original all16-intersection neutral N-MPC,one coordinate sweep,30s horizon,
10s decisions,3s yellow,physicalstep0.5s,existing spatially_heterogeneous route
and vTypes,demand1.0. Fixed OD,departure schedule,paths,reward,phase actions and
objective. No route setter,vehicle setter,routing/guidance,future demand,learning
updates or attempt to manufacture a dual10% performance claim.

## Observation, label and eligibility

Reuse the frozen H27 read-only three-clock instrumentation and full raw position,
crossing,initial-queue and receiving-lane records;no original sources modified.

Initial queued vehicles are observed within80m and speed<0.1 at actual movement
green onset,sorted distance then vehicle ID. Eligibility for the count target:
non-left-censored actual green application,initial queue>=3,known styles and a
unique static controlled movement for that incoming lane. Do not use future
departures,route choice,actual throughput or observed leader latency for
evaluation admission. Preserve every ineligible/censored/failed episode.

Window `T=10-(t_g modulo10)` seconds (10 when modulo0),ending at the next known
controller decision. This boundary is known at prediction time. Do not wait for
the observed green end or select a favorable 5s/10s cutoff. A green interruption
before this known boundary is an engineering/causality failure,not a silently
discarded difficult sample. End-of-run incomplete windows stay right-censored
and explicitly unavailable. Label is the confirmed crossing count of these
initial stopped vehicles on their single controlled movement during `(t_g,t_g+T]`.
New arrivals are outside this narrowly defined target,not missing total service.
Report this limitation;passing does not establish all-arrival queue forecasts.

Teleport/ambiguous/disappearance censoring of an initial-prefix vehicle retains
the episode with unavailable label,never sets it tozero. Lateral moves,receiving
occupancy,G versus g,mixed style order and actual departure records retained.
Coverage of available eligible labels must be>=95%;no outcome-dependent trimming.

## One deterministic calibration, no search

Common tau is the median actual initially queued frontmost first crossing
latency over calibration non-left-censored episodes where that vehicle is the
first movement crossing. No time-range trimming. At least100 latency events,
at least10 of each leader style and at least8 owner nodes,or stop.

For headways,use calibration sequences whose first six same-movement crossings
are exactly the first six observed initially stopped queue IDs,with unique
crossing timestamps. These may have mixed styles. Use only gaps between ranks
3-4,4-5,5-6. Each gap is annotated by its following vehicle's observed style.
Common h is the median of all these gaps;h_k is the median of gaps with follower
style k. At least20 gaps per style across at least8 nodes overall and at least
4 nodes per follower style,or stop. This estimates descriptive effective
follower headways under mixed traffic,not a calibrated pure-style saturation
flow or causal effect. No leader-style pair table,coefficient,offset,extra
regularizer or receiving-dependent correction is added.

All medians must be finite and positive,otherwise stop,not clamp/fallback.
Calibration output includes every gap/first-event ID,exclusion and coverage,
pooled/style profiles and provenance hash. Freeze before reading holdouts.

## Independent predictive gate and closure

Engineering:32 existing H27 tests plus new predictor/causality/serialization
tests;exact-zero-neutral identity,legal existing actions,all16 nodes,0.5s clock,
exact3s completed yellows,unchanged hashes/reward/routes,zero optimizer steps,
physical stopped counts==halting counts,zero collisions,teleports<1% departures.
Independent reconstruction of clock,queue,window,labels,fit medians and errors.

Holdout coverage:>=100 available eligible count windows per seed,>=8 owner nodes
per seed,>=20 windows per majority initial-queue style across both seeds,>=95%
available label ratio. Missing coverage is INSUFFICIENT_PREFIX_COUNT_COVERAGE,
not a negative effect and not authorization for extra seeds/demand changes.

Primary error:MAE of integer initial-prefix counts,each eligible window equally
weighted. Pooled baseline MAE must be>0 to define gain;otherwise no incremental
benefit can be claimed. Frozen gate:behavior MAE reduction>=5% pooled across
both heldout seeds and strictlypositive reduction on each seed. Also report
absolute errors,per-node/initial-queue-style/G-g/receiving-presence strata,
seed differences and all censored labels. Behavior overprediction frequency
must not exceed pooled by more than2 percentagepoints. Do not tune from strata.

PASS permits only a separately registered all-arrival forecast/action-value
check of a minimal zero-neutral correction,not immediate control training or
dual10% claims. FAIL closes this shared-startup/style-headway branch and produces
a bounded negative-evidence report;no adding coefficients,windows,complexity
or rerunning retired heldouts to repair it. Original neutral controller stays
unchanged in either outcome. Update state/findings/log after each stage.
