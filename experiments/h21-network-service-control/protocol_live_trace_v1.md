# H21 live trace audit v1

Frozen before execution. Seeds904/905, two independent600s capture-only runs,
0.5s step, existing S4 deterministic checkpoint321, unchanged20step decisions,
3s strict yellow. Reuse run_h20_multi_actions capture harness, never its intervention
modes. Two workers maximum,900s wall timeout per run; no policy/model fitting.

Read-only instrumentation on all16intersections. Observe all incoming vehicles,
not top10; classify transitions to controlled outgoing/via lanes. Ambiguous,
disappeared, lane-change and teleport cases are counted, not made-up discharges.
Do not collect vType features. Recorded signals at endpoints alone are not proof
of full-interval saturation eligibility. No saturation labels authorized this round.

At actual base reward calls compare scheme_a adapter with production reward using
world metric cache, tolerance1e-5. Agent bonus/scaling and future predicted-state
reward remain separate pending audits. Hash existing inputs/code before/after.

Trace gate: both runs exit successfully,1200steps,16intersections instrumented,
at least1confirmed unambiguous crossing per intersection across each run,
at least16reward comparisons per run, maximum discrepancy<=1e-5,
no collisions/teleports, yellow check pass and frozen inputs unchanged.
Missing crossings fail coverage, not prove the algorithm bad. All failures retained.
Pass authorizes next frozen service eligibility/online rollout audit, not long
training or10%claim. Costs from harness are descriptive and not treatment effects.
