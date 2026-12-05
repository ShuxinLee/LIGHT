# H31A Frozen Software Protocol

Before fixture data or a simulator run, freeze design, this protocol, settings,
source modules, tests, checker and unchanged reference inputs. Actual SHA256 and
time come from registration.json; repository has no Git commit provenance.
Output must be exclusive and immutable; no overwrite of a prior attempt.

Hypothesis: a small matched phase actor/critic and three-variable constrained
variational E-step can correctly encode independent queue/delay restrictions
without modifying native reward, simulator dynamics or phase action space.
This is a falsifiable SOFTWARE statement, not that constraints are accurately
estimated in traffic or that the final policy will meet dual10percent.

## Inputs / Budget

- Numpy / Torch synthetic fixtures ONLY; seed31000 for initialization and31001
  for generated numerical examples; these are not traffic or selection seeds.
- Three-dimensional dual; eta floor1e-8; KL0.02; max400 L-BFGS-B iterations;
  feasibility tolerance1e-7, dual-gap tolerance1e-6 times max(1,abs(objective)).
- Common phase dimension10, style3, hidden16, four native actions, sixteen nodes.
- Wall timeout180seconds; no SUMO or PFRL training in this stage.
- Preserve original H29/H30 registered files and inputs, failures and exclusions.

## Checks / Termination

- Simplex/KL/cost constraints independently reconstructed, no added support.
- Infeasible/invalid/failed solver returns ABSTAIN with no actor target, never
  a fabricated feasible uniform distribution or a relaxed constraint.
- Identical initial common weights and logits/critics across neutral/BH arms;
  style maps zero; missing labels exactly neutral; capacity count identical.
- Behavior branch changes predictions when its coefficients are nonzero;
  this is sensitivity only, not useful behavior information or control benefit.
- Phase-permutation equivariance, separated actor/critic optimization ownership,
  target detachment and rejection of nonfinite/wrong-size observations.
- Independently compare production dual with primal SLSQP and simplex grid.
- Source guard: no world mutation, save/load, route/vehicle control or data reads
  from retired/holdout/formal results. Protected hashes unchanged.

All checks must pass. On software failure retain version1 artifacts, diagnose
locally and register a versioned repair rather than overwrite frozen sources.
Software PASS permits implementation of live mapping/collection/learning only;
architecture protocol alone NEVER authorizes a traffic run or formal test.
