# H29E Read-Only Failure Review v1

Registered on 2026-10-05 after the controller stopped with 14 COMPLETED and
one FAILED run, and before independent reconstruction of the batch. This is
a post-failure audit, not a new prospective performance experiment. The last
BH run failed replacing status.json with its temporary file (PermissionError).
The responsible external lock or filesystem condition has not been identified.

## Scope and Invariants

No simulation, update, seed reuse, recovery, checkpoint selection or fitting is
authorized. Do not modify the original registration, settings, source files,
runtime records, status, logs, failed fragments or gates. Keep all 15 task slots.
The failed train1823/test1923 slot remains FAILED, never COMPLETED by inference.
The original frozen auditor may create its originally specified independent
audit artifact once. All additional artifacts go to failure_review_v1.

First run that auditor once, serially, with no live screen controller/child or
other audit. Its full-batch engineering verdict must remain FAIL if one task
is incomplete. Read its individual checks to distinguish verified completed
records from completeness failures. Independently reconstruct the failed
partial gzip logs: clocks, stopped queue, dimensionless delay, tick reward,
20-tick actual stored targets, routes/types, phase/yellow spans, intent/features,
actions, updates and available episode summaries. Never invent a missing test,
final checkpoint, replay contents, weights or final optimization budget.

Freeze review source/test/protocol hashes and current input fingerprints before
execution. Preserve all original logs and seeds. A new review lock prevents
duplicate review; a completed review is skipped. Unexpected arithmetic/hash/
gzip failures mean unresolved engineering evidence, not a substituted PASS.

## Reporting and Decision Rules

Report all 15 slots, including missing test1923 for BH. Four fully observed arms
may have three-seed descriptive summaries; BH has only two observed endpoints,
explicitly n=2 observed / n=3 planned. Per-pair differences include an explicit
missing slot. No three-seed BH percentage mean or advancement score is computed.
Do not call this an engineering-complete screen or independent formal test.

Reconstruct safety from all raw training/test ticks, not just final summaries.
The original zero-teleport/collision/phase/route/type rule is unchanged. If a
completed arm already violates that necessary rule, it cannot be rescued by
finishing another seed. This is a logical necessary-condition check, not a new
threshold or a favorable seed subset. Identify any safe external baseline only
within the completed screen; do not assert global baseline supremacy.

If completed-record arithmetic/hash checks pass, the failed partial is audited,
and the candidate's necessary safety condition is already disproven, close
H29E v1 with INCOMPLETE_ENGINEERING_AND_FAILED_NECESSARY_SAFETY_GATE. Do not
spend another simulation merely to finish an already disqualified candidate.
Report missing evidence, the engineering error separately from method safety
failure, all observed metrics/costs, and final dual-10% NOT ESTABLISHED. No
confirmation/formal training is authorized. With no newly evidenced bounded
hypothesis, pause the same dbh automation after independent review of outputs.

If unexpected audit errors remain, report them explicitly and investigate only
their read-only arithmetic/format provenance; do not silently relax gates or
re-run the batch. This review alone cannot authorize a recovered training run.

Queue is actual speed<0.1m/s incoming stopped vehicles; delay is dimensionless
speed loss, not seconds/vehicle. Synthetic styles are privileged controlled
inputs; intention is current firstTLS, not future executed movement. Fixed OD,
departure schedule, routes, vTypes, reward, four actions and all 16 nodes remain
unchanged. Reserved confirmation/formal and all retired seeds stay unread.
