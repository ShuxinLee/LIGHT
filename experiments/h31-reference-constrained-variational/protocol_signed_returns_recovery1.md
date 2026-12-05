# H31B2 signed-interface local dtype recovery1

Original signed_returns_v1 registered06:15:17.293051UTC,30fixtures ran;
27PASS/3ERROR. All three fail before optimizer mutation at torch.isclose
comparing double state weights to a default float scalar. Original source,
tests, protocol, registration and failure log remain immutable. No traffic ran.

This version changes ONE guard constant to use the weights' own dtype.
New module owns the corrected guarded step; original signed model, exact
translation, expected-return target helper and numerical solver stay unchanged.
Same thirty assertions are inherited and only the actor helper dependency is
substituted. No fixture removal, changed precision, relaxed tolerance or
additional solver attempt. Original 72 source regressions still required.

Independent audit uses the original direct-primal audit implementation with
explicit dependencies selected by the new entry point: NEW settings and NEW
guarded actor step. The independent primal/target/rollback arithmetic remains
unchanged. This is not rerunning or rewriting the failed output. Both versions
are hashed. Input/library/protected hashes freeze before new fixtures;
new unique output signed_returns_recovery1. Same31002 eight synthetic cases,
gamma.99,KL.02,feasibility1e-7,relativegap1e-6,180s source-test limit.

Hypothesis: same tests now reach actual actor updates and verify original
signed costs and full nonempty optimizer/model rollback. Failure stops this
recovery; no simulation/teacher/student/screen/formal authorization is granted.
This is the only registered local dtype recovery for this interface, not a
method-selection round or new numerical optimizer. All v1 boundaries apply.
