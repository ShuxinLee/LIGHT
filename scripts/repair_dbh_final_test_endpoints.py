"""Versioned, read-only-source repair of 7F and its 7G-D reuse chain."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("travel_time", "queue", "delay", "throughput")
CORE = ("PPO", "DBH-DRL(PPO)", "BG-PPO")
SCENARIOS = ("real_observed", "calm_dominant", "balanced_high_entropy", "aggressive_dominant", "spatially_heterogeneous")
NAMES = {"PPO": "PPO", "PPO+Concat-BS": "DBH-DRL(PPO)", "PPO+Gate": "BG-PPO",
         "PPO+Gate Random-BS": "BG-PPO Random-BS", "PPO+Gate Time-Shift-BS": "BG-PPO Time-Shift-BS",
         "PPO+Gate Space-Shuffle-BS": "BG-PPO Space-Shuffle-BS"}
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
FINAL = re.compile(rf"Final Travel Time is ({NUM}), mean rewards: ({NUM}), queue: ({NUM}), delay: ({NUM}), throughput: ({NUM})")
HARMFUL = re.compile(r"Traceback \(most recent call last\)|\bKilled\b|\bTypeError\b|\bOutOfMemoryError\b|CUDA[^\n]*out of memory|"
                     r"phase index (?:error|out of range)|observation shape (?:error|mismatch)|action space error|"
                     r"reward shape (?:error|mismatch)|behavior_data error", re.I)


def parse_final_test(body: str, allow_identical_repeated: bool = False) -> dict[str, Any]:
    matches = list(FINAL.finditer(body))
    markers = list(re.finditer(r"episode:200/200\b", body))
    single = len(matches) == len(markers) == 1
    identical_repeats = (allow_identical_repeated and len(matches) == len(markers) > 1
                         and len({m.groups() for m in matches}) == 1)
    if not (single or identical_repeats) or any(m.start() <= e.start() for m, e in zip(matches, markers)):
        raise ValueError("requires one completed episode-200 marker followed by exactly one Final test line")
    if "step:3600/3600" not in body or HARMFUL.search(body):
        raise ValueError("incomplete 3600-step run or harmful error in log")
    values = [float(v) for v in matches[0].groups()]
    if not all(math.isfinite(v) for v in values) or any(values[k] < 0 for k in (0, 2, 3, 4)):
        raise ValueError("invalid physical final-test metric")
    row = dict(zip(("travel_time", "reward_if_available", "queue", "delay", "throughput"), values))
    row["final_test_line_number"] = body[:matches[0].start()].count("\n") + 1
    row["final_test_line"] = body.splitlines()[row["final_test_line_number"] - 1]
    row["completed_record_count"] = len(matches)
    row["all_final_line_numbers"] = ";".join(str(body[:m.start()].count("\n") + 1) for m in matches)
    row["execution_provenance_status"] = "SINGLE_COMPLETED_RECORD" if single else "DUPLICATE_EXECUTION_RECORDS_REVIEW_REQUIRED"
    return row


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("refusing an empty repair table")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list] = defaultdict(list)
    for row in rows:
        groups[(row["scenario_name"], row["method"])].append(row)
    result = []
    for (scenario, method), values in sorted(groups.items()):
        if {int(r["seed"]) for r in values} != {42, 43, 44} or len(values) != 3:
            raise ValueError("all three paired seeds must be retained")
        out = {"scenario_name": scenario, "method": method, "n_seeds": 3, "endpoint": "FINAL_TEST"}
        for metric in METRICS:
            sample = [float(r[metric]) for r in values]
            out[metric + "_mean"] = statistics.mean(sample)
            out[metric + "_std"] = statistics.stdev(sample)
        result.append(out)
    return result


def average_ranks(values: list[float], higher: bool = False) -> list[float]:
    directed = [-v if higher else v for v in values]
    return [1 + sum(v < x for v in directed) + (sum(v == x for v in directed) - 1) / 2 for x in directed]


def rank_scenarios(summary: list[dict]) -> list[dict]:
    groups: dict[str, list] = defaultdict(list)
    for row in summary:
        groups[row["scenario_name"]].append(dict(row))
    result = []
    for rows in groups.values():
        for metric in METRICS:
            ranks = average_ranks([r[metric + "_mean"] for r in rows], metric == "throughput")
            for row, rank in zip(rows, ranks):
                row[metric + "_rank"] = rank
        for row in rows:
            row["mean_metric_rank"] = statistics.mean(row[m + "_rank"] for m in METRICS)
        for row, rank in zip(rows, average_ranks([r["mean_metric_rank"] for r in rows])):
            row["composite_rank"] = rank
        result.extend(sorted(rows, key=lambda r: (r["composite_rank"], r["method"])))
    return result


def paired_gains(rows: list[dict], comparisons: list[tuple[str, str]]) -> tuple[list[dict], list[dict]]:
    index = {(r["scenario_name"], r["method"], int(r["seed"])): r for r in rows}
    paired, summary = [], []
    for scenario in sorted({r["scenario_name"] for r in rows}):
        for candidate, baseline in comparisons:
            for metric in METRICS:
                values = []
                for seed in (42, 43, 44):
                    c = float(index[scenario, candidate, seed][metric])
                    b = float(index[scenario, baseline, seed][metric])
                    if b <= 0:
                        raise ValueError("percentage needs a positive baseline; do not invent a value")
                    gain = (c - b) / b * 100 * (1 if metric == "throughput" else -1)
                    values.append(gain)
                    paired.append({"scenario_name": scenario, "candidate": candidate, "baseline": baseline,
                                   "seed": seed, "metric": metric, "candidate_value": c, "baseline_value": b,
                                   "difference_candidate_minus_baseline": c - b, "improvement_percent": gain,
                                   "win": gain > 0, "endpoint": "FINAL_TEST"})
                summary.append({"scenario_name": scenario, "candidate": candidate, "baseline": baseline, "metric": metric,
                                "n_seeds": 3, "improvement_mean_percent": statistics.mean(values),
                                "improvement_std_percent": statistics.stdev(values), "seed_wins": sum(x > 0 for x in values),
                                "all_three_improve": all(x > 0 for x in values), "endpoint": "FINAL_TEST"})
    return paired, summary


def run_repair(destination: Path, allow_identical_repeated: bool = False) -> dict:
    allowed = (ROOT / "outputs/behavior_signal_summary/final_test_endpoint_repair").resolve()
    destination = destination.resolve()
    destination.relative_to(allowed)
    if destination.exists():
        raise FileExistsError("repair versions are immutable; choose a new version directory")
    old_f_path = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/summary_by_seed.csv"
    old_d_path = ROOT / "outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/summary_by_seed_with_real_observed.csv"
    status_path = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/bg_ppo_200ep_run_status.csv"
    old_f, old_d, status = read_csv(old_f_path), read_csv(old_d_path), read_csv(status_path)
    if len(old_f) != 18 or len(status) != 18 or Counter(r["status"] for r in status) != {"COMPLETED": 18}:
        raise ValueError("7E needs all 18 completed source runs")
    if len(old_d) != 45 or {r["scenario_name"] for r in old_d} != set(SCENARIOS):
        raise ValueError("7G-D source must contain all 45 records and five scenarios")
    if {(r["method"], int(r["seed"])) for r in old_f} != {(m, seed) for m in NAMES for seed in (42, 43, 44)}:
        raise ValueError("7F config/seed matrix is incomplete or duplicated")
    status_index = {r["prefix"]: r for r in status}
    inventory = {}
    for path in (old_f_path, old_d_path, status_path):
        inventory[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    differences = []

    def repair_row(old: dict, stage: str) -> dict:
        if old["status"] != "COMPLETED":
            raise ValueError("uncompleted source row")
        path = (ROOT / old["log_path"]).resolve()
        path.relative_to(ROOT)
        raw = path.read_bytes()
        relative = path.relative_to(ROOT).as_posix()
        inventory[relative] = hashlib.sha256(raw).hexdigest()
        try:
            parsed = parse_final_test(raw.decode("utf-8-sig"), allow_identical_repeated and stage == "7G-D")
        except ValueError as exc:
            raise ValueError(f"{relative}: {exc}") from exc
        new = {**old, **parsed}
        for metric in METRICS:
            differences.append({"stage": stage, "scenario_name": old.get("scenario_name", "real_observed"),
                                "method": NAMES.get(old["method"], old["method"]), "seed": old["seed"], "metric": metric,
                                "old_value": float(old[metric]), "final_test_value": new[metric],
                                "changed": not math.isclose(float(old[metric]), new[metric], abs_tol=1e-9, rel_tol=0),
                                "source_log": relative, "final_test_line_number": new["final_test_line_number"]})
        new.update(endpoint="FINAL_TEST", repair_version=destination.name, log_sha256=inventory[relative],
                   log_path=relative, notes="Final test endpoint re-extracted; original data retained; reward excluded from comparison")
        return new

    seven_f = []
    for old in old_f:
        s = status_index[old["prefix"]]
        if (old["config"], old["seed"], old["method"]) != (s["config"], s["seed"], s["experiment_name"]):
            raise ValueError("7E status/source identity mismatch")
        row = repair_row(old, "7F")
        row.update(scenario_name="real_observed", engineering_method=old["method"], method=NAMES[old["method"]],
                   episodes=200, steps=3600, test_steps=3600)
        seven_f.append(row)
    f_index = {(r["method"], int(r["seed"])): r for r in seven_f if r["method"] in CORE}
    seven_d = []
    for old in old_d:
        if old["method"] not in CORE or (old["episodes"], old["steps"], old["test_steps"]) != ("200", "3600", "3600"):
            raise ValueError("7G-D config identity differs")
        row = repair_row(old, "7G-D")
        if row["scenario_name"] == "real_observed":
            reference = f_index[row["method"], int(row["seed"])]
            if row["prefix"] != reference["prefix"] or row["config"] != reference["config"]:
                raise ValueError("reused run is not the same 7E artifact")
            if any(row[m] != reference[m] for m in METRICS):
                raise ValueError("inconsistent final test reuse")
            row["reuse_status"] = "REUSED_EXISTING_200EP_FINAL_TEST_REPAIRED"
        seven_d.append(row)
    f_summary, d_summary = mean_std(seven_f), mean_std(seven_d)
    f_core = [r for r in f_summary if r["method"] in CORE]
    comparisons = [("DBH-DRL(PPO)", "PPO"), ("BG-PPO", "PPO"), ("BG-PPO", "DBH-DRL(PPO)")]
    f_pair, f_gain = paired_gains([r for r in seven_f if r["method"] in CORE], comparisons)
    d_pair, d_gain = paired_gains(seven_d, comparisons)
    placebo_pair, placebo_gain = paired_gains(seven_f, [("BG-PPO", m) for m in NAMES.values() if m.startswith("BG-PPO ")])
    f_rank, d_rank = rank_scenarios(f_core), rank_scenarios(d_summary)
    changed = lambda stage, scenario=None: len({(r["scenario_name"], r["method"], r["seed"]) for r in differences
                                              if r["stage"] == stage and r["changed"] and (scenario is None or r["scenario_name"] == scenario)})
    repeated = [{k: r[k] for k in ("scenario_name", "method", "seed", "log_path", "completed_record_count", "all_final_line_numbers")}
                for r in seven_d if r["completed_record_count"] > 1]
    result = {"generated_at": datetime.now().astimezone().isoformat(),
              "status": "REPAIRED_WITH_EXECUTION_PROVENANCE_CAVEAT" if repeated else "PASS",
              "version": destination.name, "seven_f_rows": len(seven_f), "seven_d_rows": len(seven_d),
              "seven_f_changed_runs": changed("7F"), "seven_d_changed_runs": changed("7G-D"),
              "seven_d_real_observed_changed_runs": changed("7G-D", "real_observed"),
              "original_sources_modified": False, "reward_ranked": False, "formal_external_baseline_audit": "PENDING",
              "repeated_identical_completed_records": repeated,
              "manuscript_regenerated": False, "new_training_runs": 0,
              "artifact_count_hashed": len(inventory)}
    # All source and pairing validations happen before creating a repair version.
    destination.mkdir(parents=True)
    outputs = {
        "seven_f_summary_by_seed.csv": seven_f, "seven_f_summary_mean_std.csv": f_summary,
        "seven_f_core_ranking.csv": f_rank, "seven_f_ablation_by_seed.csv": f_pair,
        "seven_f_ablation_mean_std.csv": f_gain, "seven_f_placebo_by_seed.csv": placebo_pair,
        "seven_f_placebo_mean_std.csv": placebo_gain, "seven_g_d_summary_by_seed.csv": seven_d,
        "seven_g_d_summary_mean_std.csv": d_summary, "seven_g_d_core_ranking.csv": d_rank,
        "seven_g_d_ablation_by_seed.csv": d_pair, "seven_g_d_ablation_mean_std.csv": d_gain,
        "endpoint_changes.csv": differences,
    }
    for name, rows in outputs.items():
        write_csv(destination / name, rows)
    for path, digest in inventory.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError("source file changed during read-only repair")
    (destination / "source_manifest.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    (destination / "repair_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Final-test endpoint repair", "", f"Status: {result['status']}. Sources retained; no training or manuscript regeneration.", "",
             f"7F: {len(seven_f)} rows re-read; {result['seven_f_changed_runs']} metric tuples changed.",
             f"7G-D: {len(seven_d)} rows re-read; {result['seven_d_changed_runs']} changed, including "
             f"{result['seven_d_real_observed_changed_runs']} reused real_observed runs.", "",
             "## Corrected core ranking", "",
             "Equal-weight average of four within-scenario metric ranks; ties get average ranks.",
             "Lower travel time/queue/delay and higher throughput are favorable. Sample std uses ddof=1.",
             "Reward is not ranked. n=3 seeds; ranks are descriptive, not an inference test.", "",
             "| Scenario | Method | Travel mean | Queue mean | Delay mean | Throughput mean | Composite rank |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in d_rank:
        lines.append(f"| {r['scenario_name']} | {r['method']} | {r['travel_time_mean']:.4f} | {r['queue_mean']:.4f} | "
                     f"{r['delay_mean']:.4f} | {r['throughput_mean']:.2f} | {r['composite_rank']:.2f} |")
    lines += ["", "## Reuse and claim boundaries", "",
              "The old 7F table selects episode-200 training metrics. The repair selects the later",
              "Final test values after checking completion and harmful errors. Logged final precision is",
              "retained; no hidden full-precision estimate is invented. Percentage summaries average",
              "paired seed gains, not ratios of aggregate means.", "",
              "The real_observed baseline is existing observed-feature/default-dynamics evidence, not",
              "a calibrated real-driver dynamics experiment. Synthetic controlled scenarios retain their",
              "own vehicle dynamics. Compare algorithms within a scenario, not cross-scenario absolute scores.",
              "Old 7F, 7G-D reuse summaries, dependent figures, ablations/placebos and manuscript statements",
              "must not be reused as final-test evidence without checking this version. Originals remain",
              "historical artifacts, not silently corrected publications. Claims of favorable real_observed",
              "travel/queue performance require retraction or revision wherever based on those old rows.",
              "External DQN/PressLight baseline endpoint consistency and final manuscript propagation remain",
              "pending. This repair does not certify the entire paper or prove H18 effective."]
    if repeated:
        lines += ["", "## Repeated completed executions: explicit caveat", "",
                  "The default strict audit initially rejected these logs. Explicit numerical-only repair",
                  "was permitted because ALL repeated Final tuples, including reward, are identical at",
                  "logged precision and each has a completion marker. No best/last-result selection occurs.",
                  "Different timestamps and repeated runner/extra-worker start records require an execution",
                  "provenance review. Do not claim these logs show exactly one worker or use repetitions",
                  "as independent seeds. Checkpoint provenance is not certified by numerical agreement."]
        for r in repeated:
            lines.append(f"- {r['scenario_name']} / {r['method']} / seed {r['seed']}: {r['completed_record_count']} "
                         f"completed records; Final lines {r['all_final_line_numbers']}; {r['log_path']}")
    (destination / "repair_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--allow-identical-repeated-finals", action="store_true",
                        help="Numerical-only repair of identical repeated 7G-D completions with an explicit provenance caveat")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.version):
        raise ValueError("version must be a simple directory name")
    print(json.dumps(run_repair(ROOT / "outputs/behavior_signal_summary/final_test_endpoint_repair" / args.version,
                               args.allow_identical_repeated_finals), indent=2))


if __name__ == "__main__":
    main()
