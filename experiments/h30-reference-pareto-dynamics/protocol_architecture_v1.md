# H30A frozen software-only protocol

Created before implementation on2026-10-06. This protocol authorizes no SUMO
execution, policy training, checkpoint reading, confirmation or formal tests.

Hypothesis under test here: the small nested paired-response predictor and
joint reference guard correctly implement their stated algebra and boundaries.
It is not a test of control improvement or behavior utility.

- Config: settings_architecture_v1.json.
- Module: utils/traffic/reference_pareto_dynamics.py.
- Test: tests/test_h30_reference_pareto_dynamics.py.
- Runner: scripts/check_h30_architecture.py --prepare.
- New outputs only: outputs/behavior_signal_summary/dbh_h30/architecture_v1/.
- Freeze actual protocol/config/source hashes before executing fixtures.
- Existing registration or output is never replaced. A failed prepare preserves
  artifacts and requires separately versioned recovery, not silent reuse.
- Budget: one source-only preparation and deterministic unittest suite, no GPU,
  no simulation or learned policy optimization.

Required fixtures: nested common-coefficient equality; zero initial optional
effect; missing-label exact neutral fallback; no input/tensor mutation; paired
targets retain signs; fixed deterministic ridge fit and calibration quantile;
same dimensional storage; inference cannot use labels; empty/unsupported or
storage-infeasible candidates fallback; queue-only/delay-only or native-reward
tradeoffs rejected; all16 native actions required; illegal/fractional/nonfinite
inputs rejected; tie rule and positive conservative joint improvements checked.

PASS requires every fixture, new-source forbidden-setter audit and preservation
of original H29 registered source/config/input hashes to pass. PASS permits
only implementing the separately specified fresh paired replay harness and
performing its own pre-data registration. It does not authorize traffic by
itself. FAIL preserves logs and closes or locally versions engineering repair.

No old service/Q research is reopened, no retired/reserved test file is read,
no metric/reward/action/OD/route/vType change, no Word/PDF or claimed10% result.
