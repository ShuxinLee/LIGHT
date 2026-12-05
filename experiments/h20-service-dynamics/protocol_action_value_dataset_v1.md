# Pre-action action-value pilot contract

Registered before new collection/fitting. Prior predictive NLL and feedback
diagnostics are not policy benefits. No fitting on seeds821-823.

Hypothesis: pre-action behavior history improves ranking of legal phase actions
under the same frozen feedback continuation beyond matched traffic-only inputs.
Simulator train seeds831/832/833; held-out841/842/843. Model seeds851/852/853.
First engineering collector smoke seed830 only, two branches, not model data.
No collector batch or fitting until smoke verifies pre-action timestamp and
identical prefix, immutable route/config/checkpoint hashes and physical safety.

Model input per target: per existing legal phase, aggregate incoming queued
vehicle count, incoming vehicle count, mean speed and downstream vehicle count;
current phase onehot, candidate phase onehot. Phase count must be4 or STOP for
separate schema registration. Traffic-only branch has six zero behavior slots.
History branch: pre-action pooled acceleration mean/std and deceleration share,
available-history fraction, sample count and observed time span. Both branches
receive availability/sample/span in common traffic inputs too, so missingness
alone is not attributed to behavior. Six behavior slots contain three history
statistics and three reserved zeros, not duplicate availability regressors.
Oracle vType proportions are excluded from
the deployable model. No future crossings/discharge labels in inputs. Historical
samples must end at or before decision time; reject future or nonfinite values.

Prospective collection grid: sorted intersection ranks0,5,10,15; time300s.
For each of six seeds, one baseline trajectory and three nonbaseline alternatives
per location, total13runs/seed=78runs, each600s. Four action outcomes/state with
baseline shared across locations. Initial action held10s, then same frozen
S4 checkpoint seed321 argmax feedback. Two workers, timeout900s/run, no retries.
This budget is a small-sample pilot (12training states,12held-out states), not
publication-grade evidence. Shared baselines are correlated, not independent.
Save per-step safety and action logs; invalid branches retained and block gate.

Target: paired change of network queued-vehicle-seconds over300-600s, divided by
300 for mean stopped count difference. Secondary lane-speed-loss difference over
same window, not manuscript delay. Preserve all signs. Freeze ordinary ridge
regression alpha1 with train-only standardization for traffic/history; no search
over architectures or held-out alpha. Model seed fields retained for provenance,
but deterministic ridge has no seed variability and is fit once per variant.
Report held-out MAE, within-state action ranking and regret, aggregated by simulator
seed, not branch-level significance. Identical model capacity and regularization.

Pilot promotion: all safety/identity/timestamp checks pass, history MAE at least
1% lower and action-selection regret lower than traffic-only on at least2/3
held-out seeds, no seed regret deterioration exceeding5% of its baseline mean
absolute nonzero action effect. Zero denominator => inconclusive. Failure stops
promotion; no reselection on this held-out set. Passing only authorizes larger
independent validation and real-update smoke, not a10percent control claim.
