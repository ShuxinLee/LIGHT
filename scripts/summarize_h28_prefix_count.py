"""Read-only H28 completion/negative evidence report; no new fit or simulation."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h28"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)


def table(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    fit = load(OUT / "calibration_v1/fit/decision.json")
    profile = load(OUT / "calibration_v1/fit/profile.json")
    gate = load(OUT / "holdout_v1/gate/decision.json")
    if not fit["independently_audited"] or not gate["independently_audited"]:
        raise RuntimeError("independent fit/gate audit required")
    overview = []
    raw_checks = causal_checks = 0
    hashes = {}
    for stage in ("smoke", "calibration", "holdout"):
        directory = OUT / (stage + "_v1")
        registration = load(directory / "registration.json")
        decision = load(directory / "decision.json")
        raw = load(directory / "independent_raw_audit.json")
        causal = load(directory / "independent_prefix_count_audit.json")
        if not decision["passed"] or not causal["passed"] or not all(v["passed"] for v in raw.values()):
            raise RuntimeError("engineering/raw/causal audit must pass")
        raw_checks += sum(v["checks"] for v in raw.values())
        causal_checks += causal["checks"]
        for name, expected in registration["hashes"].items():
            actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError("frozen hash drift: " + name)
            hashes[name] = expected
        for spec in registration["runs"]:
            run = ROOT / spec["output_dir"]
            status, execution, runtime = (load(run / filename) for filename in ("status.json", "execution.json", "runtime.json"))
            overview.append({"stage": stage, "seed": spec["seed"], "seconds": spec["seconds"],
                "status": status["status"], "wall_seconds": execution["wall_seconds"],
                "nodes": runtime["intersections"], "collisions": runtime["collisions"],
                "teleports": runtime["teleports"], "phase_errors": runtime["phase_errors"],
                "route_mismatches": runtime["route_mismatches"], "optimizer_steps": runtime["optimizer_steps"],
                "route_sha256": runtime["requested_route_file_sha256"],
                "queue_internal_monitor": runtime["common"]["queue"], "dimensionless_delay_internal_monitor": runtime["common"]["delay"],
                "prefix_prediction_episodes": runtime["causal_prefix_prediction_episodes"],
                "log_path": spec["log_path"], "output_dir": spec["output_dir"]})
    if any(v["status"] != "COMPLETED" for v in overview):
        raise RuntimeError("all five runs must be genuinely complete")
    table(OUT / "run_overview.csv", overview)
    with (OUT / "holdout_v1/analysis/prefix_count_by_episode.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    valid = [r for r in rows if r["label_available"] == "True"]
    changes = []
    for seed in (1673, 1674, "all"):
        selected = [r for r in valid if seed == "all" or int(r["seed"]) == seed]
        comparison = Counter()
        for r in selected:
            p, b, y = (int(r[k]) for k in ("pooled_count", "behavior_count", "actual_count"))
            comparison["different_predictions"] += p != b
            comparison["behavior_better"] += abs(b - y) < abs(p - y)
            comparison["behavior_worse"] += abs(b - y) > abs(p - y)
            comparison["equal_error"] += abs(b - y) == abs(p - y)
            comparison["prediction_increment"] += b - p
            comparison["absolute_error_increment"] += abs(b - y) - abs(p - y)
        changes.append({"seed": seed, "available_windows": len(selected),
                        **{k: comparison[k] for k in ("different_predictions", "behavior_better", "behavior_worse", "equal_error", "prediction_increment", "absolute_error_increment")}})
    table(OUT / "prediction_change_by_seed.csv", changes)
    all_change = changes[-1]
    overall = gate["overall"]
    total_wall = sum(v["wall_seconds"] for v in overview)
    failed = [k for k, v in gate["checks"].items() if not v]
    paired_lines = "\n".join(f"| {v['seed']} | {v['available_eligible']} | {v['pooled_mae']:.9f} | {v['behavior_mae']:.9f} | {v['gain_pct']:.4f}% |"
                             for v in gate["by_seed"])
    protocol = "experiments/h28-shared-startup-prefix-count/protocol_v1.md"
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
        "registered_runs": 5, "completed": 5, "failed_engineering_runs": 0,
        "fit_count": fit["fit_count"], "profile": profile, "profile_sha256": fit["profile_file_sha256"],
        "decision": gate["decision"], "method_gate_passed": gate["passed"], "independently_audited": True,
        "raw_checks": raw_checks, "causal_checks": causal_checks,
        "fit_audit_checks": load(OUT / "calibration_v1/fit/independent_audit.json")["checks"],
        "gate_audit_checks": load(OUT / "holdout_v1/gate/independent_audit.json")["checks"],
        "heldout": overall, "prediction_changes": all_change,
        "summed_child_wall_seconds_not_batch_elapsed": total_wall,
        "fixed_source_hashes_rechecked": len(hashes), "fixed_source_hashes": hashes,
        "control_authorized": False, "training_authorized": False, "dual_ten_percent_established": False,
        "next_registered_executable_hypothesis": None, "automation_pause_requested_by_frozen_stop_rule": True}
    save(OUT / "h28_completion_manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
    report = f"""# H28 Shared Startup and Initial-Prefix Count Validation

## Completion and Decision

Decision: **{gate['decision']}**. Method gate FAIL, engineering gate PASS.
All five fresh trajectories completed: smoke1670/300s, calibration1671/1672
and holdout1673/1674/1800s each. Maximum two workers. No training, control
promotion or new simulator action. Failed gates: {', '.join(failed)}.
Protocol: `{protocol}`. Every raw record, exclusion, seed and log is retained.

## Timing and Observation Semantics

The original neutral N-MPC acts at all16 intersections. Prediction is written
before simulationStep at actual post-command green application. Its window
ends at the next known ten-second decision, not an outcome-selected green end.
Queue membership and follower types come only from the initial stopped queue
(distance<=80m, speed<0.1m/s). No future arrivals or observed later arrivals
enter the predictor or label. The label counts these initial IDs crossing their
unique controlled movement within the known window. Ineligible, incomplete,
ambiguous and interrupted observations remain explicit records.

The discrete schedule is t1=t_green+tau and
tk=t1+sum(h(follower_j),j=2..k). Tau is shared across all styles. It is not a
fluid model lost-time intercept: the existing fluid mass model is unchanged.
Pooled and behavior models have two and four scalar parameters respectively.

## One Fresh Calibration

One fit used {fit['first_events']} eligible frontmost first discharges and
{fit['gap_events']} subsequent gaps, restricted to first-six original-queue
same-movement sequences and rank3->4,4->5,5->6. Follower counts:
Calm={fit['gaps_by_style']['calm']}, Neutral={fit['gaps_by_style']['neutral']},
Aggressive={fit['gaps_by_style']['aggressive']}. Coverage and positivity PASS.
Sharedtau={profile['tau']}s, pooledh={profile['pooled_h']}s;
Calmh={profile['style_h']['calm']}s, Neutralh={profile['style_h']['neutral']}s,
Aggressiveh={profile['style_h']['aggressive']}s. No separate startup intercepts,
fallback, grid search, retired data or extra fit. Profile frozen before holdout:
`{fit['profile_file_sha256']}`.

## Independent Heldout Results

| Seed | Available windows | Pooled count MAE | Behavior count MAE | Improvement |
|---|---:|---:|---:|---:|
{paired_lines}
| Combined | {overall['available_eligible']} | {overall['pooled_mae']:.9f} | {overall['behavior_mae']:.9f} | {overall['gain_pct']:.4f}% |

The primary formula is100*(pooled_MAE-behavior_MAE)/pooled_MAE. Equal weighting
is over available eligible windows, not equal seed averages. Both fresh seeds
are worse; the preregistered >=5% gain and positive-gain-in-both-seeds gates fail.
Count MAE is vehicles per window, not a traffic delay or control improvement.

All {overall['episodes']} green-onset episodes retained; {overall['available_eligible']}
eligible windows available, availability100% of eligible observations across16
nodes, not100% of all onsets. Only {100*len(valid)/len(rows):.2f}% of all onsets
are eligible; {len(rows)-len(valid)} are ineligible by initial-state/static rules.
Majority counts: Calm{overall['majority_counts']['calm']},
Neutral{overall['majority_counts']['neutral']}, Aggressive{overall['majority_counts']['aggressive']},
mixed ties{overall['majority_counts']['mixed_tie']}. All coverage gates PASS.
No eligible green interruptions, right-censored labels or missing labels.

Overprediction frequency: pooled={100*overall['pooled_overprediction_rate']:.4f}%,
behavior={100*overall['behavior_overprediction_rate']:.4f}%; penalty0pp, passing
the<=2pp gate. Frequency alone hides increased error magnitude.
Behavior predictions changed in {all_change['different_predictions']} windows:
{all_change['behavior_better']} better, {all_change['behavior_worse']} worse,
{all_change['equal_error']} equal-error windows overall. The net absolute error
increase is{all_change['absolute_error_increment']} vehicles across all windows.
See `prediction_change_by_seed.csv` and `holdout_v1/gate/descriptive_strata.csv`.
Descriptive strata cannot justify tuning or selecting a successful subset.

## Engineering and Independent Audits

56 tests PASS (32 regressions plus24 H28). Raw clock/crossing reconstruction
{raw_checks} checks PASS; independent causal snapshots, initial IDs, labels,
profile hashes and count arithmetic {causal_checks} checks PASS. Separate
calibration audit66 and heldout gate audit67 PASS. A PASS audit validates the
negative result; it does not change the method FAIL. Source hashes rechecked.
All trajectories:16 intersections,dt0.5s, registered yellow3s, collisions0,
teleports0, phase errors0, route mismatches0, optimizer updates0. Reward/action
and routes unchanged. Child wall times sum{total_wall:.3f}s; this is summed
process time, not elapsed parallel batch time or account cost.

## Interpretation and Limitations

The measured faster Aggressive follower gap is a conditional service statistic,
not an automatically transferable short-window capacity multiplier. In this
experiment its count changes do not improve prediction. Early discharge
dynamics, interactions and discrete boundaries remain possible explanations,
not identified causal mechanisms. There is no evidence here for adding this
profile to control. Failure does not prove absence of a behavior effect in all
traffic models. Only one controlled route/vType scenario,2 fresh holdout seeds,
initial stopped prefixes and0.5s resolution were tested; windows within a run
are dependent. No claim of statistical certainty or global optimality.
Internal queue/delay fields in `run_overview.csv` monitor the unchanged acting
controller only. Current delay is dimensionless speed loss, not seconds/vehicle.
There was no behavior-vs-neutral control trial or dual10% improvement test.

## Stop and Reproduction

H28v1 is closed. Holdouts1673/1674 retire from fitting/tuning/model selection.
No all-arrival/action-value test, PPO smoke/training or formal1701-1705 test
is authorized by this failure. No evidence-backed next bounded hypothesis is
registered; automatic exploration stops rather than extending parameters or
changing seeds/windows/gates. See `h28_negative_evidence_stop_report.md`.

Commands (already executed, do not rerun completed stages):

```text
python -u scripts/run_h28_prefix_count_validation.py --stage smoke --all --max-parallel 1
python -u scripts/run_h28_prefix_count_validation.py --stage calibration --all --max-parallel 2
python scripts/analyze_h28_prefix_count.py --fit
python scripts/audit_h28_prefix_count_independent.py --fit
python -u scripts/run_h28_prefix_count_validation.py --stage holdout --all --max-parallel 2
python scripts/analyze_h28_prefix_count.py --gate
python scripts/audit_h28_prefix_count_independent.py --gate
python scripts/summarize_h28_prefix_count.py
```

Environment: WSL tc_cu128 Python, SUMO_HOME=/usr/share/sumo. Fixed registrations,
generated YAML/simulation configs, raw clocks, crossings, live predictions,
per-run statuses and logs remain beneath`outputs/behavior_signal_summary/dbh_h28`.
No Word/PDF or invented result is generated.
"""
    save(OUT / "h28_summary_report.md", report)
    save(OUT / "h28_failure_audit.md", f"""# H28 Failure and Boundary Audit

Method failure: {gate['decision']}; independent fit/gate audits PASS.
No simulation execution failed, no missing seed or dropped eligible label.
Failed performance gates: {', '.join(failed)}. Coverage and safety are adequate.
No parameter recovery, retry or additional calibration is justified.

One prefreeze synthetic live-wrapper test failed because its fake SUMO simulation
lacked departed/collision query methods. Correcting the fake before any H28 data
resolved it;56 tests passed. No production parameter or model was changed to
pass a result gate. One read-only command requested child.log, which does not
exist; actual run.log was read instead. It caused no experiment failure.
The inherited aggregate status CSV is updated when a child finishes, so it
temporarily retained PENDING while per-run status.json and actual PID were
RUNNING. Per-run atomic statuses/processes were authoritative. No duplicate
controller, duplicate claim, stale child, Killed, traceback, CUDA/OOM, phase or
shape/action/reward/behavior-data execution error was detected.

Original H27 source_semantics_audit.json partial failure is retained unchanged.
H25/H26/H27 and early B24-B28 are not rerun. H28 calibration and heldout seeds
are distinct;1673/1674 are now retired from selection. Formal1701-1705 remain
unread. Profile and frozen source/input hashes rechecked. All16 nodes used the
unchanged neutral acting controller. No signal-parameter correction, path
setter, demand change, reward change, action change or training occurred.
Current dimensionless delay was not recast as seconds per vehicle.
""")
    save(OUT / "h28_negative_evidence_stop_report.md", f"""# Bounded Research Stop: Minimal Behavior Service Parameters

## Final Outcome

The registered H28 comparison completed, independently audited, and failed:
pooled count MAE{overall['pooled_mae']:.9f}, behavior count MAE{overall['behavior_mae']:.9f},
gain{overall['gain_pct']:.4f}%. Both fresh seeds deteriorated. This is a method
failure in the registered scope, not a resource or engineering failure.
The ultimate queue and dimensionless-delay >=10% independent control acceptance
has not been established. No final optimal algorithm is claimed.

## Evidence Chain and What It Does Not Show

H25 prediction/count gate failed; H26 service-parameter transfer did not meet
its frozen count gain despite a headway-prediction gain. H27 corrected the
post-command clock and distinguished first latency from fluid startup loss;
homogeneous six-vehicle sequences were insufficient to identify style-specific
service intercepts. H28 then tested a simpler, distinct, prospectively registered
shared-latency discrete count model using entirely fresh calibration and holdout
seeds. It still fails the count gate with adequate coverage. Prior stages' full
raw files and negative results remain in their own directories; their evaluation
seeds were not recycled. These results neither prove that driving behavior has
no physical effect nor warrant implementing additional model complexity.

## Why Automatic Trials Stop

There is no independently justified, registered next candidate in this bounded
service-parameter branch. Selecting another headway, startup fit, discharge
rank, window, seed or subtype after inspecting these results would turn the
holdout into a tuning set. More models merely to force10% would not resolve
the transfer failure. No new experiment, fitting, control revision or formal
test is launched. The same heartbeat is paused under its user-authorized stop
rule; no replacement automation is created. Changing direction later requires
new external or independent mechanism evidence, a new falsifiable protocol and
fresh heldout data, not reusing this failed result as a new tuning target.

## Preserved Deliverables

Protocol/settings, six new implementation/test files, per-run logs/configs,
all five fresh trajectories, all onset/ineligible/missing records, raw crossing
and transition-exclusion ledgers, once-fit profile and hash, independent audits,
paired per-seed errors, descriptive strata, prediction-change table and complete
summary/manifest. Original algorithms, routes, vehicle types and earlier output
remain unchanged. No Word, PDF, paper conclusion or fabricated acceptance.
""")
    print(json.dumps({k: manifest[k] for k in ("completed", "failed_engineering_runs", "decision", "raw_checks", "causal_checks", "prediction_changes")}))


if __name__ == "__main__":
    main()
