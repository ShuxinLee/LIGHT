from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.utils import load_config
from scripts.run_dbh_h7_jobs import build_jobs


CONFIG_EXPECTATIONS = {
    "smoke_redesign_h7_shared_ppo_lc": (1, False),
    "smoke_redesign_h7_shared_dbh_logit_residual_ppo": (1, True),
    "exp_redesign_h7_shared_ppo_lc": (50, False),
    "exp_redesign_h7_shared_dbh_logit_residual_ppo": (50, True),
    "confirm_redesign_h7_shared_ppo_lc": (200, False),
    "confirm_redesign_h7_shared_dbh_logit_residual_ppo": (200, True),
}


def add(checks: list[tuple[str, bool, str]], name: str, passed: bool, detail: str) -> None:
    checks.append((name, bool(passed), detail))


def run_audit(root: Path) -> tuple[bool, list[tuple[str, bool, str]]]:
    checks: list[tuple[str, bool, str]] = []
    protocol = root / "experiments" / "h7-behavior-conditioned-logit-residual" / "protocol.md"
    add(checks, "protocol_exists", protocol.exists(), str(protocol))

    for config_name, (episodes, behavior_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{config_name}.yml"
        add(checks, f"config_exists:{config_name}", path.exists(), str(path))
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        redesign = config["redesign_h7"]
        add(checks, f"no_duplicate_yaml:{config_name}", not duplicate_errors, str(duplicate_errors))
        add(checks, f"episodes:{config_name}", config["trainer"]["episodes"] == episodes, str(config["trainer"]["episodes"]))
        add(checks, f"behavior_state:{config_name}", world["behavior_state"]["enabled"] is behavior_enabled, str(world["behavior_state"]["enabled"]))
        add(checks, f"only_signal_control:{config_name}", bool(world["only_signal_control"]), str(world["only_signal_control"]))
        add(checks, f"no_route_guidance:{config_name}", bool(world["disable_route_guidance"]), str(world["disable_route_guidance"]))
        add(checks, f"no_reroute:{config_name}", bool(world["disable_reroute"]), str(world["disable_reroute"]))
        add(checks, f"no_dynamic_assignment:{config_name}", bool(world["disable_dynamic_assignment"]), str(world["disable_dynamic_assignment"]))
        add(checks, f"behavior_reward_off:{config_name}", not bool(world["behavior_reward"]["enabled"]), str(world["behavior_reward"]["enabled"]))
        for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{config_name}", redesign[field] is False, str(redesign[field]))
        if behavior_enabled:
            add(checks, f"residual_width_32:{config_name}", config["model"]["h7_residual_hidden"] == 32, str(config["model"]["h7_residual_hidden"]))
            add(checks, f"actor_only:{config_name}", redesign["actor_only_behavior_path"] is True and redesign["critic_behavior_path"] is False, str(redesign))

    expected = {
        "smoke": (2, {131}, 1, 300),
        "screen": (6, {131, 132, 133}, 50, 3600),
        "confirm": (6, {141, 142, 143}, 200, 3600),
    }
    for mode, (count, seeds, episodes, steps) in expected.items():
        jobs, _ = build_jobs(root, mode)
        add(checks, f"job_count:{mode}", len(jobs) == count, str(len(jobs)))
        add(checks, f"seeds:{mode}", {int(row["seed"]) for row in jobs} == seeds, str(sorted({int(row["seed"]) for row in jobs})))
        add(checks, f"episodes:{mode}", {int(row["episodes"]) for row in jobs} == {episodes}, str({row["episodes"] for row in jobs}))
        add(checks, f"steps:{mode}", {int(row["steps"]) for row in jobs} == {steps}, str({row["steps"] for row in jobs}))
        for field in ("run_name", "prefix", "output_dir", "log_path"):
            values = [str(row[field]) for row in jobs]
            add(checks, f"unique_{field}:{mode}", len(values) == len(set(values)), str(len(values)))
        add(checks, f"config_paths:{mode}", all((root / "configs" / "tsc" / f"{row['config']}.yml").exists() for row in jobs), "all job config paths")

    source = (root / "agent" / "shared_dbh_logit_ppo.py").read_text(encoding="utf-8")
    forbidden_calls = ("setRoute(", "rerouteTraveltime(", "changeTarget(")
    add(checks, "no_route_mutation_calls", not any(token in source for token in forbidden_calls), str(forbidden_calls))
    add(checks, "h7_marker_present", "SharedDBHLogitResidualPPOH7" in source, "runtime marker")
    add(checks, "fallback_gate_present", "residual = reliability * delta" in source, "reliability gate")
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks: list[tuple[str, bool, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H7 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "This audit covers protocol/config/job/source boundaries. Unit tests and smoke",
        "are separate entry gates. A PASS does not authorize screening by itself.",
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
            "- Fixed OD and fixed route paths.",
            "- Signal-phase actions only.",
            "- Scheme A reward and PPO objective unchanged.",
            "- Behavior reward, rerouting, route guidance, and dynamic assignment disabled.",
            "- H7 screening remains unlaunched until unit tests and smoke also pass.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen H7 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h7_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H7 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
