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
from scripts.run_dbh_h14_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h14-causal-recurrent-memory/protocol.md": "AA7594D19D697A4E9EAF29FDF042C4C015676081FB60B97BE9E387B336839355",
    "outputs/behavior_signal_summary/dbh_redesign_h14_pre_run/hypothesis_selection.md": "92CE82AA945E1F4B65AD0969A75A78D5FA8B70941720876CE4BA53A2C9E141DC",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h14_shared_ppo_lc": (1, False),
    "smoke_redesign_h14_shared_recurrent_ppo": (1, True),
    "exp_redesign_h14_shared_ppo_lc": (50, False),
    "exp_redesign_h14_shared_recurrent_ppo": (50, True),
    "confirm_redesign_h14_shared_ppo_lc": (200, False),
    "confirm_redesign_h14_shared_recurrent_ppo": (200, True),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def add(checks, name, passed, detail) -> None:
    checks.append((name, bool(passed), str(detail)))


def run_audit(root: Path):
    checks = []
    for relative, expected in EXPECTED_HASHES.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"frozen_hash:{relative}", actual == expected, actual)

    manifest_path = root / "experiments/h14-causal-recurrent-memory/frozen_implementation_hashes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    inherited_h4, _, _ = load_config(str(root / "configs/tsc/exp_redesign_h4_shared_ppo_lc.yml"))
    for name, (episodes, recurrent_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world, model, h14 = config["world"], config["model"], config["redesign_h14"]
        smoke = name.startswith("smoke_")
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"steps:{name}", config["trainer"]["steps"] == (300 if smoke else 3600), config["trainer"]["steps"])
        add(checks, f"test_steps:{name}", config["trainer"]["test_steps"] == (300 if smoke else 3600), config["trainer"]["test_steps"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"] is True, world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"] is True, world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"] is True, world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"] is True, world["disable_dynamic_assignment"])
        add(checks, f"behavior_state_off:{name}", world["behavior_state"]["enabled"] is False, world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", world["behavior_reward"]["enabled"] is False, world["behavior_reward"]["enabled"])
        add(checks, f"recurrent_flag:{name}", h14["recurrent_memory"] is recurrent_enabled, h14["recurrent_memory"])
        for field in ("parameter_sharing", "pooled_rollouts", "per_intersection_gae"):
            add(checks, f"{field}:{name}", h14[field] is True, h14[field])
        for field in ("behavior_input", "objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h14[field] is False, h14[field])
        if recurrent_enabled:
            add(checks, f"actor_memory:{name}", h14["actor_recurrent_memory"] is True, h14["actor_recurrent_memory"])
            add(checks, f"critic_memory:{name}", h14["critic_recurrent_memory"] is True, h14["critic_recurrent_memory"])
            add(checks, f"gru32:{name}", h14["recurrent_cell"] == "GRU" and h14["recurrent_hidden_width"] == 32, h14["recurrent_hidden_width"])
            add(checks, f"sequence16:{name}", h14["recurrent_sequence_length"] == 16 and model["h14_sequence_length"] == 16, h14["recurrent_sequence_length"])
            add(checks, f"residual_zero:{name}", float(h14["recurrent_residual_initialization"]) == 0.0 and h14["recurrent_residual_bias"] is False, h14["recurrent_residual_initialization"])
            add(checks, f"causal_local:{name}", h14["causal_local_history_only"] is True, h14["causal_local_history_only"])
            add(checks, f"hidden_isolation:{name}", h14["per_intersection_hidden"] is True and h14["cross_intersection_carryover"] is False and h14["cross_episode_carryover"] is False, "isolated")
        if smoke:
            add(checks, f"smoke_update_interval:{name}", model["update_interval"] == 16, model["update_interval"])
        else:
            add(checks, f"formal_update_interval_unchanged:{name}", model["update_interval"] == inherited_h4["model"]["update_interval"], model["update_interval"])

    expected_jobs = {
        "smoke": (2, {271}, 1, 300),
        "screen": (6, {271, 272, 273}, 50, 3600),
        "confirm": (6, {281, 282, 283}, 200, 3600),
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

    candidate_source = (root / "agent/shared_recurrent_ppo.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h14_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h14.py").read_text(encoding="utf-8")
    entry_source = (root / "scripts/evaluate_dbh_h14_entry_gate.py").read_text(encoding="utf-8")
    source = candidate_source + runner_source + analyzer_source + entry_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "actor_reuses_h4_modules", all(token in candidate_source for token in ("self.fc1 = base_actor.fc1", "self.fc2 = base_actor.fc2", "self.out = base_actor.out")), "H4 actor path")
    add(checks, "critic_reuses_h4_modules", all(token in candidate_source for token in ("self.fc1 = base_critic.fc1", "self.fc2 = base_critic.fc2", "self.out = base_critic.out")), "H4 critic path")
    add(checks, "actor_residual_zero", "nn.init.zeros_(self.recurrent_residual.weight)" in candidate_source, "zero initialization")
    add(checks, "separate_actor_critic_gru", candidate_source.count("nn.GRU(") == 2, candidate_source.count("nn.GRU("))
    add(checks, "stores_pre_action_hidden", "_actor_pre_history.append" in candidate_source and "_critic_pre_history.append" in candidate_source, "stored old-policy hidden")
    add(checks, "sequence_partition_frozen", "contiguous_sequence_slices" in candidate_source and "self.sequence_length" in candidate_source, "sequence 16")
    add(checks, "per_intersection_gae_before_pooling", "for item in agent_data" in candidate_source and "trajectory_gae(" in candidate_source, "separate GAE")
    add(checks, "episode_boundary_guard", "episode_ids[end] != episode_ids[end - 1]" in candidate_source, "no GAE carryover")
    add(checks, "h14_runtime_markers", all(token in candidate_source for token in ("RecurrentMemoryH14", "SharedRecurrentPPOH14", "SharedRecurrentPPOH14Diagnostic")), "diagnostics")
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "smoke_requires_authorization", "--authorize_smoke" in runner_source, "explicit gate")
    add(checks, "screening_requires_authorization", "--authorize_screening" in runner_source, "explicit gate")
    add(checks, "confirmation_requires_authorization", "--authorize_confirmation" in runner_source, "explicit gate")
    add(checks, "parallel_cap_2", "max_parallel > 2" in runner_source, "frozen cap")
    add(checks, "screen_two_of_three", "queue_wins >= 2" in analyzer_source, "paired gate")
    add(checks, "confirmation_ten_percent", 'queue_improvement_mean_percent"] >= 10.0' in analyzer_source, "independent target")
    add(checks, "one_percent_guardrails", ">= -1.0" in analyzer_source, "travel/delay/throughput")
    add(checks, "safe_harmful_regex", "action.*(?:space|error)" not in analyzer_source, "no diagnostic false positive")
    add(checks, "entry_no_effectiveness", '"effectiveness_compared": False' in entry_source, "mechanism-only smoke")
    prohibited_sources = ("future_reward", "future_queue", "evaluation_metric", "return_target", "route_choice")
    add(checks, "no_future_or_route_target_tokens", not any(token in source for token in prohibited_sources), prohibited_sources)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H14 Pre-run Audit", "", f"Overall: **{'PASS' if passed else 'FAIL'}**", "",
        "A PASS authorizes only the paired 300-step smoke. The recurrent smoke",
        "entry gate must pass before the frozen 50ep screening can start.", "",
        "| Check | Status | Detail |", "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend([
        "", "## Frozen boundaries", "",
        "- Both methods use identical fixed OD, route paths, Scheme A reward, and signal-phase actions.",
        "- H14 receives only each intersection's causal local observation history.",
        "- Actor and critic use separate GRUs; recurrent hidden states never cross intersections or episodes.",
        "- Zero-initialized residual heads preserve exact H4 outputs before learning.",
        "- Smoke uses max_parallel=1; formal screening and confirmation are capped at two.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen H14 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="outputs/behavior_signal_summary/dbh_redesign_h14_pre_run/pre_run_audit.md")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H14 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
