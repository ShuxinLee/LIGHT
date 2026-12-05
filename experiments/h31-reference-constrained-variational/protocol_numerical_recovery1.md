# H31A Numerical Recovery 1: inactive-KL boundary

## Scope and negative evidence

The original architecture registration and 37 passing fixtures remain frozen.
Independent review v1 recorded 231 passing checks and one failed target-existence
check, fixture 1 of numeric seed 31001. This is a software failure, not traffic
evidence. Original result files and source are not overwritten.

Read-only diagnosis found that L-BFGS-B reported relative-function convergence
at eta approximately 5.85e-5, but cost 2 exceeded its unchanged bound by
approximately 0.0002883 and the dual gap was approximately 0.0030994. The original
implementation correctly abstained. Independently maximizing the same reward
under the linear costs and simplex gave KL 0.0182886794, below 0.02. Thus an
inactive-KL linear-program optimum, not a looser cost bound, resolves this case.

## Fixed repair

Keep the original solver, model, all 432 parameters, inputs and gates. Only when
the original solver explicitly reports numerical nonconvergence or failed
primal/KL/duality checks, run one deterministic HiGHS reward-maximizing LP with
the same support, state weights and two costs. Accept its target only if:

- simplex, nonnegativity, zero support and original costs pass;
- independently rebuilt weighted KL is at most the ORIGINAL budget plus 1e-7;
- the LP dual multipliers are finite and nonnegative, and the supported-action
  dual upper-bound inequalities hold;
- primal versus dual reward gap is within the ORIGINAL relative 1e-6 tolerance.

An LP optimum that violates KL must remain ABSTAIN. No multi-start, coefficient
tuning, replacement seed, tolerance relaxation, projected unsafe policy or
primal-only success label is permitted. Max 400 iterations remain allocated to
the original entropy dual; the added LP is one finite boundary solve, not a
traffic/architecture search. Unknown support, structurally impossible costs and
zero-KL handling are unchanged and do not invoke this recovery.

## Pre-fixture registration and checks

Use the unchanged exclusive architecture checker with recovery1 settings. Freeze
new source, tests, reviewer, protocols, all original H31 registrations/results
and old protected inputs before running tests. Run original 37 fixtures unchanged
plus 10 repair fixtures. Independent review then repeats exactly the original
eight numeric-seed31001 examples, includes the previously failing example, and
reconstructs targets using independent primal SLSQP and arithmetic, without
calling the production KL helper. Preserve all original eight examples.

No traffic seed, simulation, fitted traffic critic, teacher collection, policy
training, smoke or formal validation is authorized by this software protocol.
PASS is software-only. Any repair/review failure stops live integration until
an evidence-specific versioned investigation is registered.
