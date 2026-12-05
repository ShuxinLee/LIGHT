# Evidence Index

Provenance: ai-executed. Original evidence is linked, not regenerated or
presented as a formal result.

- Smoke audit: ../../outputs/behavior_signal_summary/dbh_redesign_h18_smoke/smoke_audit.json
- Human report: ../../outputs/behavior_signal_summary/dbh_redesign_h18_smoke/redesign_report_cn.md
- Source log paths and corrected output directories: smoke_audit.json runs entries.
- Original metadata backup: ../../outputs/behavior_signal_summary/dbh_redesign_h18_smoke/metadata_backup_20260905/
- Implementation snapshot: ../../outputs/behavior_signal_summary/dbh_redesign_h18_smoke/implementation_snapshot_20260905_232015_409307.json
- Test command: WSL tc_cu128 Python, `-W ignore::ResourceWarning -m unittest discover -s tests -p '*dbh*.py' -v`.
  Observed: 224 tests passed, including 26 H18 tests. The first command attempted
  pytest, which is unavailable; it did not run tests. No new dependency installed.
- Prior metric warning: ../../outputs/behavior_signal_summary/dbh_redesign_progress_review_20260905/progress_and_publication_review.md

The current smoke shows one accepted predictor update per nonbaseline group,
not trained forecasting success. Final smoke metrics are equal and pre-fit MSE
exceeds persistence. No comparative effectiveness ranking was used to select
or retune a design.

## 2026-09-06 continuation

- Endpoint repair: ../../outputs/behavior_signal_summary/final_test_endpoint_repair/v1/repair_audit.json
- Numerical interpretation: ../../outputs/behavior_signal_summary/final_test_endpoint_repair/v1/interpretation_cn.md
- Source inventory: ../../outputs/behavior_signal_summary/final_test_endpoint_repair/v1/source_manifest.json
- Seven new extraction tests pass. Selected broad DBH suite now passes 231 tests.
- Three logs have identical repeated completed Final values; both Final line
  numbers are retained. No best/last-run selection or additional seeds inferred.
- Preregistered future gate: ../../experiments/h18-behavior-queue-dynamics/predictive_gate_protocol_v1.md
  This is a plan, not an executed prediction dataset or result.

## 2026-09-06 execution epilogue

The preregistered gate above is now executed; its original pre-data text is preserved.

- Raw data and all models: ../../outputs/behavior_signal_summary/dbh_redesign_h18_predictive_gate/v1/
- Frozen numerical decision: decision.json (FAIL).
- Checkpoint/data replay: independent_verification.json (computational PASS, not physical safety).
- Safety characterization: signal_execution_safety_audit.json.
- Full scoped interpretation: execution_summary_cn.md.
- 6/6 trajectories; 9/9 four-epoch models; 27 exact checkpoint prediction replays.
- Final DBH test suite: 257 passed, including 22 predictive-gate tests and four tests
  that reproduce an existing safety defect. Passing characterization does not mean a safety fix.
- H17's 23 frozen files and all H18 registered original inputs remained unchanged.
- Neither H18 long training nor a new safety simulation was launched after gate failure.

## 2026-10-04 H26 post-task epilogue

- Protocol before data: ../../experiments/h26-service-parameter-applicability/protocol_v1.md.
- Full scoped report: ../../outputs/behavior_signal_summary/dbh_h26/h26_summary_report.md.
- Raw traces,calibration manifest,heldout scores,exclusions and movement strata:
  ../../outputs/behavior_signal_summary/dbh_h26/collection_v1/.
- Numerical gate FAIL,independent audit798PASS,postrun measurement audit125PASS.
- Eventheadway gain7.559992% does not substitute for countgain1.604598%<5%.
- No control correction or training launched;original inputs and all seeds retained.

## 2026-10-05 H29E closure epilogue

- Scoped final report: ../../outputs/behavior_signal_summary/dbh_h29/h29e_closure_report.md.
- Frozen original streaming audit: ../../outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/independent_audit.json.
- Read-only failure review artifacts: ../../outputs/behavior_signal_summary/dbh_h29/bounded_screen_v1/failure_review_v1/.
- Original1255checks:1251PASS,four expected completenessFAIL; whole batch remains engineeringFAIL.
- Failedpartial51PASS; independent CSV/hash/decision verifier7461PASS;14unitfixturesPASS.
- The original review reconstructs1623620physicalticks. The secondary verifier
  checks preserved reconstructions, endpoint summaries, frozen hashes and paired
  arithmetic; it does not claim a second full large-stream reconstruction.
- Fourteen complete slots and one failedBH slot are preserved. BH test1923 is
  absent; partial37full episodes plus one10sdecision cannot substitute for it.
- APC vs the only all-three safety-qualified external arm, neutral N-MPC, has
  paired queuegain11.889489% and dimensionless delaygain-10.662194%; both Q arms
  violate zero-teleport safety. Both observed BH queue increments are negative.
- No full three-seed BHmean, independent formal dual10%, global optimum or paper
  readiness is claimed. Candidate closed; existing dbh automationPAUSED;
  no new simulation, recovery, confirmation, formal test, Word orPDF generated.

## 2026-10-06 H30A redesign epilogue

- Human request: redesign the algorithm; old H29 negative evidence stays closed.
- New prospective design: ../../experiments/h30-reference-pareto-dynamics/design_v1.md.
- Frozen source-only registration and decision:
  ../../outputs/behavior_signal_summary/dbh_h30/architecture_v1/.
- Scoped report and metric clarification:
  ../../outputs/behavior_signal_summary/dbh_h30/h30a_architecture_report.md.
- Pre-data joint-support correction preserving original v1:
  ../../experiments/h30-reference-pareto-dynamics/validation_plan_v2.md.
- Forty-four new tests PASS; seventy-seven selected regression tests PASS;
  sixteen new and114 protected source/input/library hashes remain unchanged.
- No simulator, real training, calibrated model, action-value or control result
  was produced. Exact missing-label fallback and conservative algebraic
  selection are software properties, not physical safety or efficacy guarantees.
- Same dbh monitor resumed ACTIVE at30min for the newly authorized H30 direction;
  no closed batch is reopened and fresh traffic requires a separate actual freeze.
- Synthetic vType input remains privileged; matched effective fit capacity is
  unequal, with a same-capacity permutation comparator mandatory before claims.
- All old missing seeds/failures remain; retired and reserved formal results
  unread. No final dual10%, global optimality, Word orPDF claimed or generated.

## 2026-10-08 H32B3 bounded negative evidence epilogue

- Scoped stop report: ../../outputs/behavior_signal_summary/dbh_h32/h32b3_negative_evidence_stop_report.md.
- Source original19/21 failure and versioned22/616PASS remain in
  `dbh_h32/genuine_update_source_v1/` and `genuine_update_recording_source_recovery1/`.
- Actual fresh32102four-arm registration/controller/raw audit:
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_recovery1/.
- Bounded independent negative review2802PASS/0FAIL:
  ../../outputs/behavior_signal_summary/dbh_h32/genuine_update_recording_recovery1/negative_receipt_review_v1/.
- All arms first teleport1.89at1033s,2066ticks/103equal action prefixes each,
  0optimizer updates. Original engineeringFAIL preserved, not upgraded.
- Each1477CURRENT unfinished IDs retained; completed trips/TT partial summary
  unavailable. Single-tick queue/delay receipts are not endpoint effect estimates.
- C31 control hypothesis remainsUNTESTED. Direction closed and same monitor
  PAUSED; no screen/confirmation/formal read, seed removed or failed probe rerun.

## 2026-10-09 H34 bounded continuation epilogue

- New source domain registration and20fixtures/2293independentcheck receipts:
  ../../outputs/behavior_signal_summary/dbh_h34/source_domain_v1/.
- Separately frozen fresh34101full1800s gate and preserved unsafe1658.5s prefix:
  ../../outputs/behavior_signal_summary/dbh_h34/full_horizon_gate_v1/.
- Original streaming39530917scalar arithmetic/hash checksPASS, necessary native
  safetyFAIL due1teleport;small closure312checksPASS retain failure/all17SHA.
- Scope/censoring/mechanism limits and no-training decision:
  ../../outputs/behavior_signal_summary/dbh_h34/h34b_negative_evidence_stop_report.md.
- No old H33 rerun/changedgate, no trainedpolicy/behaviorincrement/dual10proof.
  User continuation and AI-suggested domain hypothesis separately attributed.

## 2026-10-12 individual-timing mechanism epilogue

- H35preserved original typed failure and MPcollector qualification failures:
  ../../outputs/behavior_signal_summary/dbh_h35/prediction_v1/ and prediction_runtime_recovery1/.
- SixqualifiedFixedTime datasets, frozen18model SHA and actual freshheldout0/0%
  labelgain: ../../outputs/behavior_signal_summary/dbh_h35/prediction_fixedtime_v1/.
- Original4303/18review kept; versionedreadonly4324/0 mathematical/tree review:
  prediction_fixedtime_v1/outcome_review_default_recovery1/.
- Full scope/negativeinterpretation report:
  ../../outputs/behavior_signal_summary/dbh_h35/h35_prediction_summary_report.md.
- H36immutable source geometry and source10fixture qualification:
  ../../outputs/behavior_signal_summary/dbh_h36/source_v1/.
- Separately registered new36100 live smoke source15/raw1291365/closure5996PASS:
  ../../outputs/behavior_signal_summary/dbh_h36/live_smoke_v1/.
- Live initialcohort/knownplan scope and unfinished/censored/no-gain caveats:
  ../../outputs/behavior_signal_summary/dbh_h36/h36_live_smoke_report.md.

## 2026-10-12 H36fullprediction completion epilogue

- Actualfullprotocol/source/hashregistration andall5fresh fullmeasurementreceipts:
  ../../outputs/behavior_signal_summary/dbh_h36/prediction_v1/.
- One6head fitSHA frozenBEFOREnewheldouts,actualselectedcoverage andcalibration:
  prediction_v1/model_manifest.json andtraining_coverage.json.
- Pairedgain0/0%,allthreearms identical, original5%predictionFAIL retained:
  prediction_v1/predictive_metrics_by_seed.csv andprediction_decision.json.
- Registeredactualtree/rowSHA/cellcoverage/calib/metric/gate independent2150checks:
  prediction_v1/independent_outcome_review_v1/result.json.
- Smallreadonly102closurechecks includeactualstylebinarybins provinglabelinputs
  notmissing;allactualstyle splits0: prediction_v1/closure_accounting_v1/result.json.
- Completecounts/unfinished/censoring/metricunits/negativeinterpretation/pause:
  ../../outputs/behavior_signal_summary/dbh_h36/h36_prediction_summary_report.md and
  h36_negative_evidence_stop_report.md. No learnedcontroller/controlbenefit tested.
