# H26 service-parameter applicability,registered before implementation and data

2026-10-04. Human authorizes testing parameter applicability before designing a
behavior correction. This is not a continuation or retuning of failed H25 v1.
Do not read/use H25 heldout1611/1612,old selection seeds,or final1701-1705.

## Questions and frozen setting

Q1: do H22 service medians transport from0.1s measurement to the current0.5s
spatially heterogeneous neutral-N-MPC environment?
Q2: do current-environment calibrated style medians improve out-of-calibration
service event and next10s count predictions over equally calibrated pooled
behavior-neutral medians? Parameter measurements are controlled synthetic,not
field calibration. Prediction gains do not establish phase-action control gains.

Fixed full16-node network,existing spatially_heterogeneous route,demand1.0,
fixed OD/departures/edges,vTypes,reward/actions,0.5s physical step,10s decisions,
3s strict yellow,30s model horizon and one coordinate sweep. Only frozen original
neutral N-MPC (headway2.6,startup0.9) acts in every trajectory. No policy update,
new route/vehicle setter or future trajectory/demand input. Current style sensing
is synthetic oracle access. Calibrated profiles never drive these simulations.

## Seeds,stage separation and budget

- Engineering smoke:1630,300s,neutral acting only.
- Collection calibration:1631/1632,1800s each.
- Collection holdout:1633/1634,1800s each.
- Fit once using calibration1631/1632 only,freeze profile file/hash before
  examining holdout outcome values. Holdout is not a tuning or model-selection set.
- Two workers maximum,1800 wallseconds/run,unique paths,locks,atomic status,
  hashes,skip completed,no blind retries. Preserve all failures and all seeds.
- The only2 fitted parameterizations are pooled and per-style medians,from the
  same eligible raw events,budget one deterministic pass. No coefficient sweep,
  clipping,order enforcement,regularizer selection,neural model or architecture.

## Measurements and labels

Reuse read-only H22 raw signal,near-stopline queued observation and confirmed
crossing collector,with its time resolution explicitly0.5s. No simulation core
changes. Retain raw signals,queues,crossings and all transition-count exclusions.
Green episodes require a before-step green character and matching after-step
green. Startup = first movement crossing time minus its green onset,provided
that vehicle was observed queued within80m during[onset-5,onset]. Startup valid
range[0.5,10]s. Headway = consecutive same-movement/green crossing difference,
provided follower was queued in preceding5s;valid range[0.5,5]s. These are
range-restricted queued service measurements,not universal saturation capacity.
Preserve every crossing's eligibility and exclusion reason;no outcome-based
exclusion. Startup<=10/headway<=5 selection must be stated in reports.

Each calibration and holdout seed needs>=10 startup and>=20 headway events per
style and>=8 node owners. Pooled calibration needs>=30 startup and>=60 headway
perstyle. No fallback fit if coverage fails. Report same-movement strata and
timing quantization. Initial startup onsets at time0 are left-censored/excluded.

At each10s boundary,serialize current physical snapshot,queue-prefix styles,
typed current arrivals and actualchosenaction. Holdout offline forecasts use the
unchanged H25 prefix transport engine;only parameter tables change. No upcoming
departures/routes inserted into a state. Both models share the same state,
action and labels. The count/queue labels and fixed eligibility are as H25:
source incoming queue>=3 and servedphase;queue errors on initially nonempty
incoming lanes. Coverage>=100 eligible service laneintervals and>=8 nodes per
holdoutseed. Unknown types are reported and excluded from service calibration,
not silently treated as a learned class.

## Frozen estimators and tests

Original H22 fixed profile:headways3.0/2.6/2.4;startup1.0/0.9/0.8.
Pooled calibration:one median headway,one median startup ignoring all styles.
Behavior calibration:three headway medians,three startup medians from same data.
No fit may use heldout outcomes. Pooled profiles set all3 style entries equal;
no lane/phase intercepts or other conditional feature. Original fixed profile is
evaluated descriptively,never selected as a replacement after observing holdout.

Read-only engineering gates:full16 legal phases,unchanged inputs,boundaries,
reward,no updates,physical stopped counts match SUMO halting counts,zero
collisions,teleport fraction<1% of actualdepartures,correct3s yellow,all raw
timestamps and mass conservation,neutral equivalence,no missing forecast.

Parameter relevance PASS requires all engineering/coverage gates,heldout
behavior-vs-pooled event headway MAE reduction>=5%,startup MAE non-worse,
next10s eligible service-count MAE reduction>=5% aggregate and non-worse on
eachholdoutseed,physical queue MAE non-worse aggregate. Arithmetic/hash audit
must independently reproduce fitted medians,heldout scores and the gate.
No significance claim at n2 trajectories;event rows are correlated within runs.

PASS authorizes only registering a small zero-neutral-limit correction based
on calibrated service differences plus a separate fresh action-value protocol;
no controller/training is automatically executed by H26. FAIL closes this
parameter direction without a new behavior module or control screen. If event
gain passes but count gain fails,report transfer/model mismatch,not control value.
If availability fails,report insufficient identification rather than no effect.
No10%/optimality/journal guarantee,manuscript or Word generation.
