# H31B2 signed native-delay interface, software only

## Motivation and falsifiable hypothesis

H31B1 seed31100 verified current features/reward but found590 negative local
native speed-loss labels. A nonnegative delay-return head is incompatible.
Keep original evaluation/reward and all frozen H31A/H31B1 files unchanged.
Hypothesis: a linear signed-delay output and exact cost translation preserve
the constrained variational problem, native expected-policy return targets,
same432 nominal model slots and full model/nonempty optimizer rollback.

## Frozen mathematical changes

Queue output stays softplus; reward and delay outputs are linear. Both arms
have identical common initialization, physical inputs, zero-initialized style
branches and432 parameters. Missing style labels give exact neutral output.
For finite sampled costs C[k], choose

`a[k] = max(0, -min(C[k]), -b[k])`.

Solve ONLY the existing recovery2 problem on C'[k]=C[k]+a[k],b'[k]=b[k]+a[k].
For normalized state weights and per-row action probabilities,
`E_q C'[k]-b'[k] = E_q C[k]-b[k]` exactly. KL, reward, support, feasibility
tolerance1e-7 and relative dual gap1e-6 are unchanged. Independently reconstruct
returned costs in ORIGINAL units; never return translated costs as native
delay and never clamp costs, targets, bounds or evaluation. No optimizer
multi-start, additional numerical recovery or relaxed gates in this stage.
Pure sampled estimates still need real coverage/error evidence BEFORE any
E-step actor target. Invalid/unsupported estimates must abstain.

Native20tick interval targets for each node:
`[r,q,d] + gamma*(1-terminal)*sum_a pi_next[a]*[R,Q,D]_next[a]`.
gamma=.99 is fixed, terminal zero bootstrapping. Queue costs nonnegative;
delay is signed. This is expected next policy, not max over actions. Targets
do not turn sampled-action labels into validated unobserved-action estimates.
No constant reward shift or physical speed bound assumption is introduced.

## Fixtures and independent audit

Fixture seed31002 only; no traffic data fitting/heldout reading. Validate signed
and zero/positive delay outputs, same arms, missing-label neutral fallback,
expected targets/terminal handling, translated sampled optimum and signed
negative budgets against a separate direct primal SLSQP formulation. Compare
zero/active constraints, no-support abstention and impossible signed bounds.
Check signed M-step acceptance, rejection with exact full model/Adam state
rollback after a NONEMPTY optimizer state, actor-only ownership and unchanged
critic weights. Retain the original72 current-feature/numerical regressions.
Any failing fixture/audit ends this version; original logs remain. No traffic
or model-selection result can be inferred from synthetic fixtures.

Registration hashes bind model/tests/auditor/protocol/settings, prior protected
registrations and current libraries BEFORE first fixture. Exclusive output
directory,180s fixture runner limit. Independent arithmetic audit must also
pass before the signed interface is marked software-compatible.

## Authorization boundary

This registration authorizes ONLY source fixtures and read-only software audit.
No simulation, teacher31101/31102, student31103,screen31201-03/31301-03,
confirmation or formal. PASS allows separately registered teacher-data and
behavioral-cloning integration, with current-feature probe NOT reused as fit
data. Full critic support, imitation safety, behavior increments and dual10%
remain unverified. All old closed branches/retired/heldout protections remain.
