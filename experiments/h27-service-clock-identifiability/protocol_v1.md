# H27: phase-application clock and service-parameter identifiability

Registered2026-10-04 before new simulator implementation/data. Human asks to
clarify startup versus service rate before deciding a minimal behavior correction.
No increase in architecture complexity. H25/H26 remain closed;do not reuse their
heldout1611/1612/1633/1634 for fitting,proposal selection or tuning. No final
1701-1705 data access. The static audit is source characterization,not new traffic
evidence and not a predictor selected using old heldout data.

## Definitions to test, not conflate

- `t_g`:post-command/pre-simulation green application timestamp.
- `t_obs`:first pre-command green observation timestamp under the old observer.
- `tau_1=t_1-t_g`:first confirmed crossing latency for an initially queued leader.
- `h_k=t_k-t_{k-1}`:successive discharge gaps within the same movement/green.
- Fluid unrestricted discharge:`C(T)=max(0,T-ell)/h`. `ell` is a service-time
  intercept,not the first crossing latency. First full vehicle mass occurs at
  `ell+h`. At a later rank n,the implied intercept is `ell_n=(t_n-t_g)-n*h`.
  A negative intercept is a diagnostic,not to be silently clipped or installed
  in a model whose validation requires nonnegative startup.
- Deterministic equal-headway discrete example:`N(T)=0` beforetau_1,otherwise
  `1+floor((T-tau_1)/h)`. This is explanatory algebra,not a new controller.

## Budget and fixed boundary

Low-cost source/fixture characterization first,using the actual unchanged
strict phase executor and existing prefix rollout. No simulator/policy fitting.
While shared short-window remaining capacity<15%,defer implementation or launch
of the fresh collector;preserve completed evidence and schedule a later check.

After quota permits and no active batch:engineering smoke1640,300s. Only if
engineering passes,measurement seeds1641/1642,1800s each,maximum2workers,
1800wallseconds/run. These are identification observations,not calibration or
holdout performance tests. No control screen follows automatically. Unique
logs/outputs,hash freezing,controller mutual exclusion,atomic claiming,skip
completed. Failed/stale jobs need evidence-based local recovery,not blind retry.

All16 intersections,original neutral N-MPC acts unchanged. Spatially
heterogeneous route,demand1.0,step0.5s,10s decisions,3s yellow,30s horizon,one
coordinate sweep. Fixed OD,actual departures,input routes/edges,vTypes,actions,
reward/objective. No learned controller,vehicle setter,future-demand input or
route changes. Use existing synthetic types only for measurement annotation.

## Required measurement implementation

Record full signal states at pre-command,post-command/pre-simulation and
post-simulation times. An isolated wrapper around `World.step_sim` can observe
after phase commands but before SUMO advances;do not edit original World methods
or change control order. Preserve the old pre-command trace alongside corrected
timestamps. Collect pre-simulation vehicle positions/types and all confirmed
crossings. Read-only crossing matching must not count teleport or ambiguous
transitions as service;preserve every exclusion and signal character.

At each actual movement green onset,record current initial stopped-queue vehicle
IDs and positions within80m,speed<0.1;sort nearest stopline first. First discharge
requires the frontmost initially queued vehicle,not an arbitrary later arrival.
Keep episodes without a crossing,episodes interrupted by phase changes and
initial left-censored green episodes with explicit status. No outcome-dependent
time-range trimming. Measurement is retrospective,not information supplied to
the acting neutral controller. Preserve all raw events and episodes.

For each usable initial queued discharge sequence,record t_1 through t_6 when
available. Descriptively tabulate same-movement/same-style sequences versus
mixed/ambiguous/reordered sequences. Later headway proxy is the median of gaps
between crossing ranks3-4,4-5,5-6;report the corresponding ell_n values at ranks
4/5/6,not a pooled fitted startup coefficient. Keep negative ell_n values and
receiving-space observations;do not interpret them as negative reaction time.

## Audit and stop rules

Engineering:all16 legal phases,0.5s clock and exact3s yellow,actual input hashes
unchanged,zero optimizer updates/reward/action/route mismatches,physical stopped
counts equal halting counts,zero collisions,teleport fraction<1%departures.
All phase applications/crossings independently reconstructible from raw traces.
No new trace may be represented as old0.5s labels or overwrite old outputs.

Identification coverage per seed:at least10 frontmost-queued first discharges
perstyle and>=8 owner nodes;later six-crossing sequences>=30 in total across
>=8 nodes,with at least10 perstyle across bothseeds. If missing,report
`INSUFFICIENT_SERVICE_INTERCEPT_IDENTIFICATION`,not no behavior effect.
If positive count-curve intercept cannot be identified or first latency differs
from current startup semantics,report the mismatch;do not force a coefficient.

This protocol permits measurement and algebraic characterization only. It
does not select a correction,fit neural or fluid parameters,test control gains
or authorize training. Any pooled-vs-style predictive calibration must be a
separate pre-data protocol with fresh calibration/holdout seeds and frozen
coverage/error gates. Only a later passing independent forecast gate can permit
deciding a minimal exact-zero-neutral correction and fresh action-value test.

Completion:independent raw clock/leader/crossing audit,coverage and source hashes,
scoped summary,all logs/seeds preserved,state/findings/log updated. Do not claim
that source algebra proves simulator service gains or dual10% control success.
