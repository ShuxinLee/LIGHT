# H31A Numerical Recovery 2: exact duplicate-state tying

Recovery1 preserved all original records and repaired all eight independent
numeric-seed31001 examples. Its 47-test run nevertheless failed one added test:
two identical rows with weights 0.25/0.75 produced a degenerate reward-LP solution
whose aggregate cost passed but whose weighted KL failed. Correctly abstaining
is not an unsafe target. Preserve this test failure and the 284-pass/2-fail review
(the two review failures are software/test accounting, not original-example
arithmetic failures).

## Algebraic repair, no new candidate or gate

Before the recovery1 solve, tie rows only when anchor probabilities, ALL four
reward values and BOTH four-action cost vectors are exactly equal. Sum their
original nonnegative normalized state weights; solve once on unique rows; expand
the identical targets to original rows. No rounding, approximate grouping,
intersection identity merging, feature grouping or pooling of unlike estimates.
This is a solver equivalence for identical estimated inputs, not an assumption
that real intersections are identical.

For a duplicate group, any untied feasible policies have the same linear costs
and objective as their weight-average policy. Convexity of KL relative to the
identical anchor gives KL(weight-average) <= weighted-average KL. Thus tying
does not lower the attainable objective and does not weaken any constraint.
Expand then independently rebuild all original-row costs, support, KL, objective
and original 1e-6 relative dual-gap certificate. Preserve original tolerance
1e-7, KL .02, maximum 400 entropy-dual iterations and one boundary reward LP.

Re-run the SAME 47 assertions, routing only recovery1's solver reference to
recovery2 in the new test module; no frozen test/source edit. Add three fixed
exact-tying assertions (weighted invariant target, zero-weight duplicate,
nonidentical-row exclusion). Independent review includes all eight original
numeric examples and the failed weighted example; derives the LP boundary dual
certificate without production helper calls and reconstructs expanded metrics.

This is the second and final registered local source-only numerical repair.
Freeze hashes BEFORE fixtures; preserve every original failure. Another failure
does not authorize simulation or another numerical sweep. No live traffic,
teacher collection, policy training, heldout evaluation or formal experiment is
authorized here. Successful software still does not establish physical safety,
critic reliability, behavior benefit or control improvement.
