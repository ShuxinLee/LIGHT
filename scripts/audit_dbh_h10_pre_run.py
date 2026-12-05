from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.utils import load_config
from scripts.run_dbh_h10_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h10-phase-structured-pressure-residual/protocol.md": "C5D920ED42259BE2EEF5443AD89A51AF2059FBCC342765E8A74A84F1F0CDFA53",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h10_shared_ppo_lc": (1, False),
    "smoke_redesign_h10_shared_pressure_residual_ppo": (1, True),
    "exp_redesign_h10_shared_ppo_lc": (50, False),
    "exp_redesign_h10_shared_pressure_residual_ppo": (50, True),
    "confirm_redesign_h10_shared_ppo_lc": (200, False),
    "confirm_redesign_h10_shared_pressure_residual_ppo": (200, True),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def add(checks, name, passed, detail):
    checks.append((name, bool(passed), str(detail)))


def run_audit(root: Path):
    checks = []
    for relative, expected in EXPECTED_HASHES.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"frozen_hash:{relative}", actual == expected, actual)

    manifest_path = root / "experiments/h10-phase-structured-pressure-residual/frozen_implementation_hashes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    for name, (episodes, residual_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        h10 = config["redesign_h10"]
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"], world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"], world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"], world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"], world["disable_dynamic_assignment"])
        add(checks, f"behavior_state_off:{name}", not world["behavior_state"]["enabled"], world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", not world["behavior_reward"]["enabled"], world["behavior_reward"]["enabled"])
        add(checks, f"residual_flag:{name}", h10["phase_pressure_residual"] is residual_enabled, h10["phase_pressure_residual"])
        add(checks, f"critic_control_only:{name}", h10["critic_pressure_input"] is False, h10["critic_pressure_input"])
        for field in ("behavior_input", "objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h10[field] is False, h10[field])
        if residual_enabled:
            add(checks, f"normalization:{name}", h10["pressure_normalization"] == "per_intersection_max_abs_floor_1", h10["pressure_normalization"])
            add(checks, f"alpha_zero:{name}", float(h10["alpha_initialization"]) == 0.0, h10["alpha_initialization"])
            add(checks, f"alpha_shared:{name}", h10["alpha_shared"] is True, h10["alpha_shared"])

    expected_jobs = {
        "smoke": (2, {191}, 1, 300),
        "screen": (6, {191, 192, 193}, 50, 3600),
        "confirm": (6, {201, 202, 203}, 200, 3600),
    }
    for mode, (count, seeds, episodes, steps) in expected_jobs.items():
        jobs, _ = build_jobs(root, mode)
        add(checks, f"job_count:{mode}", len(jobs) == count, len(jobs))
        add(checks, f"seeds:{mode}", {int(row["seed"]) for row in jobs} == seeds, sorted({int(row["seed"]) for row in jobs}))
        add(checks, f"episodes:{mode}", {int(row["episodes"]) for row in jobs} == {episodes}, {row["episodes"] for row in jobs})
        add(checks, f"steps:{mode}", {int(row["steps"]) for row in jobs} == {steps}, {row["steps"] for row in jobs})
        add(checks, f"network:{mode}", all(row["network"] == NETWORK for row in jobs), NETWORK)
        for field in ("run_name", "prefix", "output_dir", "log_path"):
            values = [row[field] for row in jobs]
            add(checks, f"unique_{field}:{mode}", len(values) == len(set(values)), len(values))

    provider_source = (root / "utils/traffic/phase_pressure.py").read_text(encoding="utf-8")
    candidate_source = (root / "agent/shared_pressure_residual_ppo.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h10_jobs.py").read_text(encoding="utf-8")
    source = provider_source + candidate_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "lane_count_only_provider", 'get_info("lane_count")' in provider_source, "current lane counts")
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "strict_phase_topology", "exactly one controlled-link entry per action" in provider_source and "duplicate lane links" in provider_source, "fail-closed topology")
    add(checks, "frozen_normalization", "max(1.0, float(np.max(np.abs(raw))))" in provider_source, "max-abs floor 1")
    add(checks, "zero_alpha_parameter", "nn.Parameter(torch.zeros" in candidate_source, "shared scalar alpha")
    add(checks, "critic_control_only_source", "class ControlOnlyPressurePPOCritic" in candidate_source, "critic ignores pressure")
    add(checks, "action_time_pressure_cache", "_cached_action_pressure" in candidate_source, "old-logp alignment")
    add(checks, "h10_marker", "SharedPressureResidualPPOH10" in candidate_source, "runtime marker")
    add(checks, "screening_requires_authorization", "--authorize_screening" in runner_source, "explicit gate")
    add(checks, "confirmation_requires_authorization", "--authorize_confirmation" in runner_source, "explicit gate")
    add(checks, "parallel_cap_2", "max_parallel > 2" in runner_source, "frozen cap")
    prohibited_sources = ("future_reward", "future_queue", "evaluation_metric", "return_target", "route_choice")
    add(checks, "no_future_or_route_target_tokens", not any(token in source for token in prohibited_sources), prohibited_sources)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H10 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "A PASS authorizes only the paired 300-step pressure probe and smoke. The smoke",
        "entry gate must pass independently before the frozen 50ep screening can start.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend(
        [
            "",
            "## Frozen boundaries",
            "",
            "- Both methods use the same fixed OD, departures, route paths, Scheme A reward, and signal action space.",
            "- Only the candidate reads current lane counts to form action-specific phase pressure.",
            "- The residual is one shared zero-initialized scalar; the critic remains control-only.",
            "- No behavior input, route mutation, future outcome, or evaluation metric enters H10.",
            "- Screening is capped at max_parallel=2; confirmation remains unauthorized before a passing screen.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit frozen H10 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h10_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H10 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
