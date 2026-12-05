"""Post-measurement descriptions only; no fit, predictor selection or control."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h27"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    stage = OUT / "collection_v1"
    audit = load(stage / "independent_analysis_audit.json")
    if not audit["passed"]:
        raise RuntimeError("independent analysis audit failed; stop scientific reporting")
    result = load(stage / "analysis/summary.json")
    with (stage / "analysis/green_episodes.csv").open(encoding="utf-8") as handle:
        episodes = list(csv.DictReader(handle))
    stats = []
    for seed in (1641, 1642):
        for style in ("calm", "neutral", "aggressive"):
            values = [r for r in episodes if int(r["seed"]) == seed and r["style"] == style
                      and r["first_status"] == "ELIGIBLE_FRONTMOST_FIRST_DISCHARGE"]
            latencies = [float(r["first_latency_seconds"]) for r in values]
            lag = [float(r["observer_lag_seconds"]) for r in values if r["observer_lag_seconds"]]
            stats.append({"seed": seed, "style": style, "first_discharges": len(values),
                "owner_nodes": len({r["intersection"] for r in values}),
                "latency_min_seconds": min(latencies), "latency_median_seconds": median(latencies),
                "latency_max_seconds": max(latencies), "old_observer_lag_median_seconds": median(lag) if lag else None,
                "old_observer_missing": len(values) - len(lag),
                "latency_histogram": json.dumps(dict(sorted(Counter(latencies).items()))),
                "descriptive_only": True})
    path = stage / "analysis/first_latency_by_seed_style.csv"
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    source = load(OUT / "source_semantics_audit_recovery1.json")
    registration = load(stage / "registration.json")
    drift = [p for p, digest in registration["hashes"].items()
             if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest]
    if drift:
        raise RuntimeError(f"source drift: {drift}")
    runs = []
    for spec in registration["runs"]:
        runtime = load(ROOT / spec["output_dir"] / "runtime.json")
        execution = load(ROOT / spec["output_dir"] / "execution.json")
        runs.append({"seed": spec["seed"], "wall_seconds": execution["wall_seconds"],
            "steps": runtime["world_steps"], "collisions": runtime["collisions"],
            "teleports": runtime["teleports"], "departures": runtime["post_command_trace"]["departed_ids"],
            "physical_queue": runtime["physical_queue"], "queue_proxy": runtime["common"]["queue"],
            "delay_speed_loss": runtime["common"]["delay"], "travel_time": runtime["travel_time"],
            "throughput": runtime["throughput"], "optimizer_steps": runtime["optimizer_steps"],
            "confirmed_crossings": audit["runs"][spec["run_name"]]["confirmed_crossings"],
            "independent_checks": audit["runs"][spec["run_name"]]["checks"]})
    with (stage / "analysis/measurement_run_overview.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)
    report = ["# H27 actual service-clock identifiability: completed measurement", "",
        "## Scope and completion", "",
        "Frozen smoke1640/300s passed, then measurement1641/1642/1800s each completed with two workers. "
        "All 16 intersections retained the unchanged neutral N-MPC controller; no optimizer updates or parameter fits. "
        "Fixed network, OD, departures, routes, vehicle types, reward and phase actions; signal control only.", "",
        f"Independent analysis/raw audit: {sum(r['checks'] for r in audit['runs'].values())} checks PASS. "
        "Completed yellow spans are exactly 3s; clocks are 0.5s. Frozen source/config/network/route hashes PASS.", "",
        "| Seed | Wall seconds | Crossings | Collisions | Teleports | Actual departures |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {r['seed']} | {r['wall_seconds']:.3f} | {r['confirmed_crossings']} | {r['collisions']} | {r['teleports']} | {r['departures']} |" for r in runs], "",
        "## Three different quantities", "",
        "`t_g` is the actual post-command/pre-simulation green application timestamp. The old observer samples "
        "before phase commands. The actual queued frontmost crossing latency is `tau_1=t_1-t_g`, not fluid lost time.", "",
        "The unchanged fluid rollout uses `C(T)=max(0,T-ell)/h`; its first complete unit of vehicle mass "
        "occurs at `ell+h`. The later rank diagnostic is `ell_n=(t_n-t_g)-n*h`, with `h` the median of "
        "gaps 3-4,4-5,5-6. Neither equality `tau_1=ell` nor `tau_1=ell+h` is imposed on measured nonuniform sequences. "
        "All negative diagnostics remain recorded; none is clipped or installed as a control parameter.", "",
        "| Seed | Frontmost style | First discharges | First latency median / range (s) | Old observer lag median (s) |",
        "|---|---|---:|---|---:|",
        *[f"| {r['seed']} | {r['style']} | {r['first_discharges']} | {r['latency_median_seconds']} / "
          f"[{r['latency_min_seconds']}, {r['latency_max_seconds']}] | {r['old_observer_lag_median_seconds']} |" for r in stats], "",
        "These are retrospective descriptive observations, not independently validated parameters or controller benefits. "
        "Spatial context, initial leader distance, sequence composition and receiving traffic remain possible confounders.", "",
        "## Registered coverage and stop decision", "",
        f"Green episodes: {result['episodes']}; valid initial-prefix six-crossing sequences: {result['six_sequences']}. "
        "All episodes without an initial stopped queue and initial left-censored greens remain in the episode table.", "",
        "| Seed | First discharges | Owner nodes | Six sequences | Six owner nodes | Same-style Calm / Neutral / Aggressive |",
        "|---|---:|---:|---:|---:|---|",
        *[f"| {c['seed']} | {c['first_discharges']} | {c['first_owner_nodes']} | {c['six_sequences']} | "
          f"{c['six_owner_nodes']} | {c['same_style_six_calm']} / {c['same_style_six_neutral']} / {c['same_style_six_aggressive']} |" for c in result['coverage']], "",
        "**Decision: INSUFFICIENT_SERVICE_INTERCEPT_IDENTIFICATION.** Same-style complete prefixes total "
        "5 Calm,0 Neutral,2 Aggressive, below the registered >=10 per style across both seeds. "
        "First-discharge and overall six-sequence coverage pass; style-specific intercept coverage fails. "
        "This is lack of identification, not proof of no driving-behavior effect.", "",
        "## Descriptive later service diagnostics", "",
        "| Stratum | Six sequences | First latency median | Later headway median | Rank4 / 5 / 6 intercept medians | Negative intercepts |",
        "|---|---:|---:|---:|---|---:|",
        *[f"| {s['style']} | {s['sequences']} | {s['first_latency_median']} | {s['later_headway_median']} | "
          f"{s['intercept_rank4_median']} / {s['intercept_rank5_median']} / {s['intercept_rank6_median']} | {s['negative_intercepts']} |" for s in result['strata']], "",
        f"{result['negative_intercept_count']} of {result['intercept_count']} rank intercept diagnostics are negative. "
        "Mixed-prefix medians do not identify a particular driver's startup loss. Receiving-lane vehicle presence "
        "is an observation, not ground truth that the lane was capacity blocked.", "",
        "## Implication and next boundary", "",
        "Do not add a behavior control module or recalibrate the existing fluid startup coefficients from these values. "
        "The actual application clock corrects the old timing label, but a universal +0.5s repair of all H26 labels "
        "cannot recover previously censored or non-frontmost crossings. H25/H26 stay closed and their heldouts retired.", "",
        "Before another control experiment, separately register a fresh read-only pooled-versus-style predictive test "
        "whose target is the actual next-window discharge count and whose timestamp/initial-prefix eligibility are explicit. "
        "It must not require unsupported homogeneous-style startup estimates, reuse old heldouts, increase demand, "
        "shorten this rank gate or promote a feature because a descriptive median looks favorable. "
        "No behavior correction, control screen or training is authorized by H27. "
        "No dual-10% control result or global optimum has been established.", "",
        "## Reproduction and evidence", "",
        "```text", "python -m unittest tests.test_h27_service_clock_collection tests.test_h27_service_clock_semantics "
        "tests.test_dbh_strict_signal_transition tests.test_h25_prefix_behavior_control tests.test_h26_service_parameter_validation",
        "python -u scripts/run_h27_service_clock_collection.py --stage smoke --all --max-parallel 1",
        "python scripts/analyze_h27_service_clock.py --stage smoke",
        "python scripts/audit_h27_service_clock_independent.py --stage smoke",
        "python -u scripts/run_h27_service_clock_collection.py --stage collection --all --max-parallel 2",
        "python scripts/analyze_h27_service_clock.py --stage collection",
        "python scripts/audit_h27_service_clock_independent.py --stage collection", "```", "",
        "Existing completed artifacts cannot be overwritten. The runner's `--resume` skips completed runs and checks frozen hashes; "
        "do not repeat the collector to manufacture coverage. Each seed's old and corrected traces, raw vehicle ticks, "
        "clock records, explicit transition-exclusion ledgers, execution checks and failure/status files are preserved.", "",
        "Sources: `collection_v1/analysis/{green_episodes,coverage,descriptive_service_strata,first_latency_by_seed_style,measurement_run_overview}.csv`, "
        "`collection_v1/analysis/summary.json`, `collection_v1/independent_raw_audit.json`, "
        "`collection_v1/independent_analysis_audit.json`, `source_semantics_audit_recovery1.json`. "
        "The original partial source audit is retained as an engineering failure artifact.", ""]
    report_path = OUT / "h27_service_clock_identifiability_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    manifest = {"derived_report_script": Path(__file__).relative_to(ROOT).as_posix(),
        "derived_report_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes_passed": not drift, "source_audit_present": bool(source),
        "scientific_decision": result["decision"], "parameter_fit_count": 0,
        "report": report_path.relative_to(ROOT).as_posix(), "first_latency_descriptions": stats}
    (OUT / "h27_completion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "decision": result["decision"], "first_latency": stats}))


if __name__ == "__main__":
    main()
