# Startup measurement implementation contract (not a registered efficacy experiment)

Existing residual-service gates do not authorize startup-model fitting.
New read-only collector must identify each intersection, lane and actual executed
phase explicitly. Detect a non-green to green interval, not an arbitrary decision
clock landmark. Initial green on simulation reset is left-censored and excluded.

Capture front-vehicle traffic/history features BEFORE the onset interval; store
feature timestamp and onset bounds. Record initially queued versus unqueued versus
empty lanes separately. Zero demand is not a zero startup latency. Follow the
original front vehicle; lane change, disappearance, teleport, collision, green
termination and horizon censoring must be explicit. Only confirmed controlled-link
crossing defines an event. Use interval likelihood for the uncertain onset time.
First crossing latency is not identical to total saturation-flow startup loss.

Record executed action and available phase identities for later action-conditioned
analysis; do not invent labels for unexecuted phases. Any branch simulation requires
a separately frozen matched-state design, identical demand and a route equivalence
audit. Never use future routes or future vehicle states as policy features.

Before simulation: implement collector and focused tests for onset timing,
initial-green censoring, empty lanes and phase interruptions; freeze new seed
splits, input hashes, bounded execution budget and label acceptance rules. Parallel
collection may use two isolated processes. No policy training is authorized by
this data-contract document. Preserve all earlier registered implementations.
