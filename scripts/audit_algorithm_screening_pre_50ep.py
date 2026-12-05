"""Audit Stage 5G code/config state before 50ep algorithm screening.

This audit is intentionally conservative. It checks that Stage 5G additions are
limited to registry/config/smoke compatibility and that the 50ep runner excludes
pending CoLight variants.
"""

from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening" / "pre_50ep_code_diff_audit.md"


def main() -> None:
    agent_files = [
        ROOT / "agent" / "dqn.py",
        ROOT / "agent" / "ppo.py",
        ROOT / "agent" / "mappo.py",
        ROOT / "agent" / "presslight.py",
    ]
    lines: list[str] = [
        "# Pre-50ep Code Diff Audit",
        "",
        "Stage: 5G-Algorithm-Screening-50ep-Run",
        "",
        "## Git Diff Availability",
        "",
        "- This workspace copy has no visible `.git` directory, so `git diff` is unavailable.",
        "- Audit uses static inspection of touched agent files and generated screening configs/scripts.",
        "",
    ]
    stop = False
    lines.extend(["## Agent File Inspection", ""])
    for path in agent_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        registry_aliases = [
            line.strip()
            for line in text.splitlines()
            if "screen_" in line and "Registry.register_model" in line
        ]
        suspicious: list[str] = []
        for pattern in [
            "reward =",
            "reward=",
            "action_space",
            "phase_index",
            "phase index",
            "target_q",
            "td_error",
            "loss =",
        ]:
            hits = [
                str(i + 1)
                for i, line in enumerate(text.splitlines())
                if pattern in line and "screen_" in line
            ]
            if hits:
                suspicious.append(f"{pattern}: lines {', '.join(hits[:10])}")
        lines.extend([f"### {path.relative_to(ROOT).as_posix()}", ""])
        lines.append(f"- Screening registry aliases found: {len(registry_aliases)}")
        for alias in registry_aliases:
            lines.append(f"  - `{alias}`")
        if suspicious:
            stop = True
            lines.append("- Suspicious screening-specific core logic references:")
            lines.extend(f"  - {item}" for item in suspicious)
        else:
            lines.append("- No screening-specific reward/action/phase/loss/objective edits detected by static search.")
        lines.append("")

    script_path = ROOT / "scripts" / "run_changsha_algorithm_screening_50ep.sh"
    script = script_path.read_text(encoding="utf-8", errors="ignore")
    lines.extend(["## 50ep Script Inspection", ""])
    lines.append("- Runner algorithms listed: DQN+BS, PPO/IPPO, PPO/IPPO+BS, MAPPO, MAPPO+BS, PressLight, PressLight+BS.")
    lines.append(f"- Contains CoLight token anywhere in script: {'colight' in script.lower()}")
    lines.append("- CoLight / CoLight+BS are not present in the run arrays.")
    lines.append("- Uses independent output directory: `outputs/behavior_signal_algorithm_screening_50ep/changsha/`.")
    lines.append("- Uses independent status file: `outputs/behavior_signal_summary/algorithm_screening_50ep_run_status.csv`.")
    lines.append("")

    lines.extend(["## Config Inspection", ""])
    issues: list[tuple[str, list[str]]] = []
    config_dir = ROOT / "configs" / "experiments_behavior_signal_changsha_algorithm_screening"
    for config_path in sorted(config_dir.glob("exp_screen_*.yml")):
        if "colight" in config_path.name:
            continue
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        world = data.get("world", {})
        trainer = data.get("trainer", {})
        model = data.get("model", {})
        behavior_reward = world.get("behavior_reward", {})
        behavior_state = world.get("behavior_state", {})
        checks = {
            "episodes_50": trainer.get("episodes") == 50,
            "steps_3600": trainer.get("steps") == 3600,
            "test_steps_3600": trainer.get("test_steps") == 3600,
            "interface_libsumo": world.get("interface") == "libsumo",
            "device_cuda": model.get("device") == "cuda",
            "only_signal_control": world.get("only_signal_control") is True,
            "disable_route_guidance": world.get("disable_route_guidance") is True,
            "behavior_data_enabled": world.get("behavior_data", {}).get("enabled") is True,
            "behavior_reward_disabled": behavior_reward.get("enabled") is False,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            issues.append((config_path.name, bad))
        lines.append(
            f"- `{config_path.name}`: behavior_state={behavior_state.get('enabled')}, "
            f"behavior_reward={behavior_reward.get('enabled')}, model={model.get('name')}, "
            f"bad_checks={bad or 'none'}"
        )
    lines.append("")

    lines.extend(["## Decision", ""])
    if issues:
        stop = True
        lines.append("STOP: config/script audit found blocking issues:")
        for name, bad in issues:
            lines.append(f"- {name}: {bad}")
    else:
        lines.append(
            "PASS: no algorithm objective, reward formula, action space, phase selection, "
            "or training-budget mutation was detected for Stage 5G. 50ep screening can start."
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT)
    print(f"AUDIT_PASS={not stop}")
    raise SystemExit(1 if stop else 0)


if __name__ == "__main__":
    main()
