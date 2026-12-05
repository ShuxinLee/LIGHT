from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.utils import load_config
from scripts.run_dbh_h8_jobs import build_jobs


CONFIG_EXPECTATIONS = {
    "smoke_redesign_h8_shared_ppo_lc": (1, False),
    "smoke_redesign_h8_shared_dbh_critic_film_ppo": (1, True),
    "exp_redesign_h8_shared_ppo_lc": (50, False),
    "exp_redesign_h8_shared_dbh_critic_film_ppo": (50, True),
    "confirm_redesign_h8_shared_ppo_lc": (200, False),
    "confirm_redesign_h8_shared_dbh_critic_film_ppo": (200, True),
}


def add(checks: list[tuple[str, bool, str]], name: str, passed: bool, detail: str) -> None:
    checks.append((name, bool(passed), detail))


def run_audit(root: Path) -> tuple[bool, list[tuple[str, bool, str]]]:
    checks: list[tuple[str, bool, str]] = []
    protocol = root / "experiments" / "h8-critic-only-behavior-conditioning" / "protocol.md"
    add(checks, "protocol_exists", protocol.exists(), str(protocol))

    for config_name, (episodes, behavior_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{config_name}.yml"
        add(checks, f"config_exists:{config_name}", path.exists(), str(path))
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        redesign = config["redesign_h8"]
        add(checks, f"no_duplicate_yaml:{config_name}", not duplicate_errors, str(duplicate_errors))
        add(checks, f"episodes:{config_name}", config["trainer"]["episodes"] == episodes, str(config["trainer"]["episodes"]))
        add(checks, f"behavior_state:{config_name}", world["behavior_state"]["enabled"] is behavior_enabled, str(world["behavior_state"]["enabled"]))
        add(checks, f"only_signal_control:{config_name}", bool(world["only_signal_control"]), str(world["only_signal_control"]))
        add(checks, f"no_route_guidance:{config_name}", bool(world["disable_route_guidance"]), str(world["disable_route_guidance"]))
        add(checks, f"no_reroute:{config_name}", bool(world["disable_reroute"]), str(world["disable_reroute"]))
        add(checks, f"no_dynamic_assignment:{config_name}", bool(world["disable_dynamic_assignment"]), str(world["disable_dynamic_assignment"]))
        add(checks, f"behavior_reward_off:{config_name}", not bool(world["behavior_reward"]["enabled"]), str(world["behavior_reward"]["enabled"]))
        add(checks, f"no_future_data:{config_name}", redesign["future_data_allowed"] is False, str(redesign["future_data_allowed"]))
        for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{config_name}", redesign[field] is False, str(redesign[field]))
        if behavior_enabled:
            add(checks, f"film_scale_025:{config_name}", config["model"]["film_scale"] == 0.25, str(config["model"]["film_scale"]))
            add(checks, f"critic_only:{config_name}", redesign["actor_behavior_path"] is False and redesign["critic_behavior_path"] is True, str(redesign))

    expected = {
        "smoke": (2, {151}, 1, 300),
        "screen": (6, {151, 152, 153}, 50, 3600),
        "confirm": (6, {161, 162, 163}, 200, 3600),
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

    source = (root / "agent" / "shared_dbh_critic_ppo.py").read_text(encoding="utf-8")
    forbidden_calls = ("setRoute(", "rerouteTraveltime(", "changeTarget(")
    add(checks, "no_route_mutation_calls", not any(token in source for token in forbidden_calls), str(forbidden_calls))
    add(checks, "h8_marker_present", "SharedDBHCriticFiLMPPOH8" in source, "runtime marker")
    add(checks, "critic_reliability_gate_present", "gamma = self.film_scale * reliability" in source and "beta = self.film_scale * reliability" in source, "critic FiLM gate")
    add(checks, "actor_ignores_behavior", "class ControlOnlyPPOActor" in source and "control, _ = _split_control_behavior" in source, "control-only actor")
    add(checks, "future_data_tokens_absent", "future_reward" not in source and "future_queue" not in source, "no future target inputs")
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks: list[tuple[str, bool, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H8 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "This audit covers protocol, config, job, source, and no-future-data boundaries.",
        "Unit tests and smoke are separate entry gates. A PASS does not authorize",
        "screening by itself.",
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
            "- The actor is behavior-blind; only the critic is conditioned.",
            "- Behavior reward, rerouting, route guidance, and dynamic assignment disabled.",
            "- H8 screening remains unlaunched until unit tests and smoke also pass.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen H8 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h8_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H8 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

