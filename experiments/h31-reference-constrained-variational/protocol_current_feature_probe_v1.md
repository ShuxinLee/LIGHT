# H31B1: Actual Current Features and Native-Reward Probe

## Registered question

Can the unchanged neutral N-MPC run fresh seed31100 continuously for300s with
all16 native4phase actions while a read-only H31 observer produces causal10+3
features and independently reconstructible native reward/queue/delay intervals?
This is reference-only ENGINEERING, not a learned-policy test, fit or efficacy.
H31A's software PASS does not authorize cost-estimate support or traffic training.
No snapshots/restores, branching oracle, future departures or old trajectory reuse.

## Concrete inputs and budget

Bind current_feature_probe_settings_v1.json and the exact generated SUMO config,
native world flags, reference planner, static net/route files, imported source
and native libraries BEFORE simulation. Seed31100 has not been used. One worker,
0.5s native tick,20ticks/10s decision,30decisions/600ticks,300s continuous traffic,
900s wall timeout. WSL-local exclusive runtime/output/mutex; copies of input and
output use SHA256 sync checks. Protected H29/H30/H31A inputs remain unchanged.
No original agent/world/trainer edit, reward change, route/type/departure change.

## Frozen observer mapping

Per native phase, attribute current incoming vehicles using their FIRST currently
observable TLS link. No executed future turn labels. A link outside the native
action union is explicitly excluded; missing/ambiguous-lane intent gets a
uniform topology-compatible assignment, separately counted, never invented.
An ambiguous controlled-link identity aborts. Assignment mass across union
must be1 for every included vehicle. Receiver lanes are deduplicated.

Static storage normalizer=sum served lane lengths/7.5m. It is a feature scale,
not a road-capacity or vType modification. Features in H31A order: intended
incoming stopped/storage, incoming mass/storage, weighted current speed/limit,
receiver count/storage, receiver stopped/storage, moving fraction(speed>=.1),
weighted current distance/lane length, (incoming mass-receiver count)/incoming
storage, native current-green indicator, min(native phase age/60,1).
No clipping of speed loss, density or evaluation metric. Current acceleration
and gap are logged equally for both arms but are NOT extra model columns.

Style=3shares minus1/3 only when ALL assigned phase mass has known current
synthetic vType labels. Otherwise exactzero+availabilityFalse; no grid-derived
vehicle labels, partial-known renormalization or default pretending to be observed.
Synthetic labels remain PRIVILEGED_CONTROLLED_INPUT. Same10fields go to both
432parameter arms, identical initialization; no actor/critic update in this probe.

## Metrics and reward

Record each tick's incoming vehicle speeds/lane limits/halting, road memberships,
native detector queue/counts and exact generated SchemeA reward, clock, signal
states and route/type receipts. Queue=mean16 of incoming stopped SUMs(speed<.1),
NOT per-lane mean. Delay=original mean lanes within roads, roads within nodes,
nodes within network of 1-mean(speed)/limit (empty lane0); signed values retained.
SchemeA=-road-averaged native detector queue -abs(incoming-outgoing counts)/
max(1,total incoming+outgoing lane count), clipped[-200,200], float32 native;
record the actual20tick mean, not endpoint. Native reward not a result ranking.

Important source-domain risk: aggressive vType speedFactor1.08 permits negative
speed-loss delay. H31A softplus/nonnegative-cost E-step cannot silently clamp it.
This probe AUDITS signed raw range and interval negative counts; it does not fit
any critic or authorize a cost transformation. Before teacher fitting/constraints,
separately register a mathematically equivalent signed-cost handling strategy or
report incompatibility. Do not turn negative delay into a fabricated zero.

## Necessary engineering gates (all required)

600ticks/30decisions;16nodes/4actions; static/runtime phase masks exact; every
current input finite; independent feature/style reconstruction maxerror<=1e-6
(float32 features), label/source and assignment arithmetic consistent;
intended-link attribution>=90% of included union mass when mass>0 (uncovered
mass/exclusions retained, not hidden); queue/delay/native tick and20tick reward
reconstruction maxerror<=1e-7; route/type/clock/action/hashes unchanged;
zero collision IDs, teleport-start IDs, illegal actions, yellow-state or duration
violations (native strict3s); model/optimizer updates zero, initial arms identical
and model bytes frozen throughout. Report unfinished trips, travel-time censoring
and signed delay range without inventing missing metrics.

Stop immediately on necessary live safety/mapping errors, preserve all partial
data/exclusions and original traceback; no retry of31100, no gate relaxation or
forced completion. Independent audit may verify a FAIL without overriding it.
PASS only permits separately registered teacher/return/imitation integration,
after signed-cost/support design is resolved; NOT50/200ep or a validated student.
