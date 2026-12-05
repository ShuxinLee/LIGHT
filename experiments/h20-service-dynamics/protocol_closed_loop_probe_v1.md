# Closed-loop continuation diagnostic, preregistered

Question: does the same frozen feedback policy respond to queues introduced by
the prescribed phase intervention, rather than replaying stale future requests?
Prior open-loop batch remains FAILED; this new estimand does not repair its result.

Budget: six600s runs, paired control/intervention at seeds821,822,823, fixed
sorted-intersection rank5 and intervention300-310s. Reusing these seeds is
explicitly diagnostic and not independent evidence or model selection. No other
target/time search, no automatic retries, no policy optimization. Maximum2workers.
Use original S4 checkpoint seed321 epoch200, fixed OD/routes/departures, scale1,
strict3s yellow,0.5s step and10s decision interval. Freeze resolved configs and all
inputs. Preserve logs and unique outputs, check locks before launch.

Control computes test=True actions at every decision from current observations.
Intervention does the same but replaces target request at300s by (a+1) modulo
existing phases until310s. From310s all intersections use their own current
observations again. Do not overwrite actor logits, route paths, action/reward
definitions or force service afterward. PPOAgent.get_action(test=True) uses
argmax, as verified in source; assert test=True and track calls in the adapter.
No policy random variates are consumed. Both processes use the same simulator
seed, but state-dependent SUMO RNG consumption after divergence is not assumed
pathwise equal. Explain this limitation, rather than claiming perfect CRN pairing.

Gate: control/intervention prefix through300s identical in all recorded states;
only prescribed requested action overridden; no overrides after310s; no collision
or teleport during all600s; every complete yellow interval3s; hashes unchanged.
Record phase-service gaps, target vehicle stop durations when present, action
divergence after310s, and network queued-vehicle-seconds/lane-speed-loss over
300-360s and300-600s, both fixed in advance. These are diagnostic metrics, not
the manuscript final-test metrics. No10percent claim or post-hoc winner selection.

If a target receives no renewed service, or safety fails, report continued
failure. If closed-loop safety passes, separately validate an action-conditioned
model with pre-action inputs before genuine update smoke and full-network paired
screening. Feedback response alone does not show behavior information is useful.
