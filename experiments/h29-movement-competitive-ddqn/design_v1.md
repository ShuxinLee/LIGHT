# H29: Movement-Competitive Double-DQN Redesign

Date: 2026-10-04. Status: architecture prototype, NOT a validated controller.

## 1. Why a new algorithm rather than another service-table correction

The human request is to redesign the algorithm, not keep extending the closed
service-parameter branch. H24-H28 remain closed; their raw records, failures,
protocols and retired seeds remain intact.

- H24 neutral N-MPC improved the historical queue proxy and dimensionless delay
  relative to MaxPressure, but its behavior version did not beat the matched
  neutral version. The historical queue proxy is not strict stopped queue.
- H25 ordered typed service worsened departure-count prediction.
- H26 improved headway prediction without passing the departure-count gate.
- H27 found a clock mismatch and insufficient homogeneous sequences, not absence
  of all behavior effects.
- H28 used a shared first latency and corrected count semantics, yet the heldout
  behavior count MAE was 0.673843334860 versus pooled 0.653687585891, a
  -3.083391730904% improvement. Both seeds lost. This is a method failure, not
  an engineering failure.

The rejected inference is therefore: a style-dependent discharge headway is
automatically a useful controller parameter. Additional startup tables, neural
service predictors or coefficient tuning are NOT this redesign.

## 2. New control mechanism

Working name: **APC-DDQN**, Arrival-and-Pressure Movement-Competitive Double-DQN.
Its matched behavioral candidate is **BH-APC-DDQN**. These are research names,
not established algorithm superiority or novelty claims.

The agent learns the value of the existing signal phases directly from the
unchanged traffic-control reward. Its small shared movement encoder pools
traffic movements into their actual permitted phases, then compares competing
phases. No fluid service rollout, startup intercept, fixed style headway,
behavior pressure multiplier, PPO-logit residual or new reward is used.

The currently moving demand is an observable *approach indicator*, not a claimed
accurate forecast. For the fixed decision interval Delta=10s:

\[
D_m(t)=\sum_{v\in V_m(t)}\mathbf{1}[v_v(t)\geq0.1,
                 d_v(t)\leq v_v(t)\Delta].
\]

This does not read future trajectories or departure schedules. It asks whether
an approaching group could matter during the next phase decision, while the Q
function learns its realized control value. A red signal or a downstream queue
can invalidate a constant-speed arrival estimate; this limitation must remain
explicit rather than disguised as a physical service model.

## 3. Traffic-only representation, identical in both arms

Each current movement has ten causal features:

| Feature | Scale / source |
| --- | --- |
| Current incoming stopped mass assigned to this movement | count/20; speed<0.1m/s |
| Current destination stopped count | count/20 |
| Current incoming occupancy assigned to this movement | count/20 |
| Destination occupancy | count/20 |
| Effective moving demand D_m | count/20 |
| Pooled speed | mean(speed/lane speed limit) |
| Pooled current acceleration | clip(mean(acceleration)/3,-1,1) |
| Pooled current leader gap | clip(mean(gap)/50,0,1) |
| Whether the current green serves this movement | boolean |
| Current phase age | clip(seconds/60,0,1) |

Count features are clipped to [0,10]. Empty speed/acceleration/gap pools are zero.
Gap must be available with verified SUMO leader semantics before integration;
negative/no-leader sentinels must not be averaged as actual gaps.

Incoming mass is assigned using the currently observable next controlled
movement. It must not be duplicated for every possible outgoing turn. Missing
movement attribution is separately recorded and uses the same topology-only
fallback in both arms; it is not resolved by reading future route trajectories.

No behavior label, composition file or service profile enters APC-DDQN. The
neutral arm has the same access to current positions, speeds, accelerations,
gaps, receiving-lane occupancy and phase information as the behavioral arm.

## 4. The single optional behavior input block

BH-APC-DDQN adds a 15-dimensional per-movement block, not an additional network:

- Three observed style proportions among vehicles with known labels.
- Three style-conditioned speed means minus the pooled speed mean.
- Three style-conditioned acceleration means minus the pooled acceleration mean.
- Three style-conditioned leader-gap means minus the pooled valid-gap mean.
- Three style-presence indicators.

All means use the same scales as the neutral features. An absent style has zero
centered mean and presence=0; its mean is NOT treated as a measured zero-speed
vehicle. If no label is available, the whole optional block is zero and the
candidate falls back to the neutral representation. Known-label coverage and
sample counts are logged separately; unknown vehicles are not relabelled Neutral.

This makes the hypothesis about **conditional response information beyond pooled
kinematics**, not a fixed rule that Aggressive drivers deserve more green.

Current synthetic vType labels, if used, are privileged controlled-scenario
inputs, NOT field-inferred driving styles. Intersection-grid aggregate behavior
proportions cannot manufacture per-vehicle labels or class-conditioned means.
If actual label attribution is unavailable, the behavioral arm must remain
unavailable; the traffic-only backbone can still be tested without it.

## 5. Model and learning rule

The runtime phase-movement incidence matrix M is built from
`build_phase_topology(intersection)`, preserving the native action order. Never
copy the eight-phase `grid4x4` mapping into the current four-phase network.

\[
h_m=\phi_\theta([u_m,b_m]),\qquad z_p=\sum_m M_{pm}h_m.
\]

\[
Q_\theta(s,p)=f_\theta(z_p)+\frac{1}{|\mathcal P|-1}
\sum_{q\ne p}\psi_\theta([z_p,z_q,z_p-z_q,O_{pq}]),
\quad O_{pq}=\mathbf1[\sum_mM_{pm}M_{qm}>0].
\]

For one valid phase the competition term is zero. O is phase *overlap*, NOT a
proof of traffic-signal conflict safety. Safety still comes from the unchanged
world action/transition implementation and the independent simulation audit.

The prototype has a 25->20->20 movement encoder, a 20->1 phase head, and a
61->20->1 pair head: **2,222 parameters in either arm**. The first layer's
behavior columns initialize to zero. Both arms share identical initial weights
and optimizer settings under each paired seed. The neutral arm internally zeros
the optional block and does not query the behavior source.

The subsequent agent will use the existing **PFRL DoubleDQN implementation**, not
a new handwritten replay or TD engine:

\[
y_t=r_t+\gamma(1-d_t)
 Q_{\bar\theta}(s_{t+1},\arg\max_{p\in\mathcal P}Q_\theta(s_{t+1},p)).
\]

The legacy MPLight agent's native queue reward is NOT automatically compatible
with the current frozen Scheme A reward. The new wrapper must use the same
existing reward adapter as its matched comparator, with equality tests. Changing
the reward to help a method pass is forbidden. The learner wrapper, replay,
live feature collection and optimizer schedule are **not implemented yet**.

## 6. What is actually new relative to closed directions

| Closed design | H29 difference |
| --- | --- |
| H1 PPO-ATS | Structured shared movement-to-phase Q values, not richer flat PPO observation |
| H11 count deltas | Current movement-specific approaching demand and pooled kinematics, not previous-count subtraction |
| B24 PPO style-count actor residual | New Double-DQN backbone; conditional kinematics; no residual on PPO logits |
| B25-B28 behavior pressure/service priors | No hand-coded style multiplier or transfer of a service table to action ranking |
| H24-H28 service rollout/prefix count | No discharge predictor fitting or physics-table calibration; reward-based phase values |

This is an adaptation inspired by published phase-demand representations and
the repository's FRAP/MPLight family. It is not a reproduction of official
Advanced-MPLight or proof that the adaptation improves performance.

## 7. Bounded verification sequence, not an open-ended sweep

1. Architecture tests and read-only movement/phase source audit. Then a separately
   registered two-arm real-update smoke. Tests are not traffic experiments.
2. Common-metric matched-budget backbone screening against current reproduced
   PPO, native MaxPressure and neutral N-MPC. No behavior superiority claim is
   made if the new traffic-only backbone is worse or unsafe.
3. On exactly the same backbone and pooled traffic input, paired neutral versus
   behavioral short screening. Same parameters, seeds, environment transitions,
   learner schedule and evaluation. A label-shuffle placebo is authorized only
   by a separately frozen conditional protocol, not by reusing heldouts.
4. Fresh confirmation and independent formal evaluation only after all registered
   safety and improvement gates pass. No post-hoc coefficient, seed, architecture
   or reward changes.

Suggested budget is three 50ep paired screening seeds and three fresh 200ep
confirmation training seeds; the independent formal evaluation seeds are not
used for selection. These are design suggestions, **not a frozen executable
training batch**. The learner schedule, common safety criteria and all hashes
must be registered before simulations. No simulation is authorized by this
architecture document alone.

The final acceptance remains >=10% improvement in both actual stopped queue and
the current dimensionless speed-loss delay against the safety-qualified strongest
matched-budget baseline, with travel-time/throughput and cross-seed audits. It
is a success condition, not a loss or a promise. The behavior module must also
beat its matched neutral arm; winning only against MaxPressure is insufficient
to establish behavior value. If the bounded candidate fails, report and close it.

## 8. Current implementation boundary

Implemented: runtime-order layout helper, capacity-matched Q network, synthetic
fixture tests. Not implemented: SUMO feature collector, PFRL agent registration,
training configs/controller, experiment analysis and independent control audit.

No new traffic simulation, fit, PPO update, policy training, formal seed access,
Word or PDF generation occurred in this redesign turn. The existing `dbh`
automation was reactivated for the newly authorized bounded integration direction;
its quota-aware followup is temporarily three hours. At shared short capacity10%,
further implementation/simulation is deferred until capacity resets. This does
not authorize long training before a separate execution protocol and entry gates.
