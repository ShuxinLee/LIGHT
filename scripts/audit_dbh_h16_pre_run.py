from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.ppo import PPOActor, PPOCritic
from agent.shared_local_critic_head_ppo import (
    LocalHeadPPOCritic,
    routed_critic_forward,
    unique_parameters,
)
from common.utils import load_config
from scripts.run_dbh_h16_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h16-local-critic-heads/protocol.md": "2477CC06C37CE75CC6EB710E4AC059A896C1112834A6AF291C56A6BDFE2F9A23",
    "outputs/behavior_signal_summary/dbh_redesign_h16_pre_run/hypothesis_selection.md": "B178427F9130060FF46E30CE9E8D18F137ABB07DB59C3258E3E67121B8A5A838",
    "literature/h16_local_critic_heads.md": "B3C16A7C70983D164AF25C9A20DB8253557EDE3CDBD8B745D2391C029681D840",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h16_shared_ppo_lc": (1, False),
    "smoke_redesign_h16_shared_local_critic_heads_ppo": (1, True),
    "exp_redesign_h16_shared_ppo_lc": (50, False),
    "exp_redesign_h16_shared_local_critic_heads_ppo": (50, True),
    "confirm_redesign_h16_shared_ppo_lc": (200, False),
    "confirm_redesign_h16_shared_local_critic_heads_ppo": (200, True),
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

    manifest_path = root / "experiments/h16-local-critic-heads/frozen_implementation_hashes.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    inherited_h4, _, _ = load_config(
        str(root / "configs/tsc/exp_redesign_h4_shared_ppo_lc.yml")
    )
    for name, (episodes, local_heads) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world, model, h16 = config["world"], config["model"], config["redesign_h16"]
        smoke = name.startswith("smoke_")
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"steps:{name}", config["trainer"]["steps"] == (300 if smoke else 3600), config["trainer"]["steps"])
        add(checks, f"test_steps:{name}", config["trainer"]["test_steps"] == (300 if smoke else 3600), config["trainer"]["test_steps"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"] is True, world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"] is True, world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"] is True, world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"] is True, world["disable_dynamic_assignment"])
        add(checks, f"behavior_data_off:{name}", world["behavior_data"]["enabled"] is False, world["behavior_data"]["enabled"])
        add(checks, f"behavior_state_off:{name}", world["behavior_state"]["enabled"] is False, world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", world["behavior_reward"]["enabled"] is False, world["behavior_reward"]["enabled"])
        add(checks, f"local_heads_flag:{name}", h16["local_critic_heads"] is local_heads, h16["local_critic_heads"])
        add(checks, f"shared_actor:{name}", h16["shared_actor"] is True, h16["shared_actor"])
        add(checks, f"shared_critic_trunk:{name}", h16["shared_critic_trunk"] is True, h16["shared_critic_trunk"])
        add(checks, f"behavior_input_false:{name}", h16["behavior_input"] is False, h16["behavior_input"])
        for field in ("pooled_rollouts", "per_intersection_gae", "global_advantage_normalization"):
            add(checks, f"{field}:{name}", h16[field] is True, h16[field])
        for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h16[field] is False, h16[field])
        if local_heads:
            add(checks, f"actor_not_personalized:{name}", h16["actor_personalization"] is False, h16["actor_personalization"])
            add(checks, f"sixteen_heads:{name}", h16["distinct_scalar_critic_heads"] == 16, h16["distinct_scalar_critic_heads"])
            add(checks, f"head_copy_initialization:{name}", h16["critic_head_initialization"] == "exact_h4_copy", h16["critic_head_initialization"])
            add(checks, f"rank_routing:{name}", h16["sample_head_routing"] == "intersection_rank", h16["sample_head_routing"])
            add(checks, f"no_agent_id_observation:{name}", h16["agent_id_observation"] is False, h16["agent_id_observation"])
        if smoke:
            add(checks, f"smoke_update_interval:{name}", model["update_interval"] == 16, model["update_interval"])
        else:
            add(checks, f"formal_update_interval_unchanged:{name}", model["update_interval"] == inherited_h4["model"]["update_interval"], model["update_interval"])

    expected_jobs = {
        "smoke": (2, {311}, 1, 300),
        "screen": (6, {311, 312, 313}, 50, 3600),
        "confirm": (6, {321, 322, 323}, 200, 3600),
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

    torch.manual_seed(1616)
    base_actor = PPOActor(5, 3, 8, 8)
    base_critic = PPOCritic(5, 8, 8)
    state = torch.randn(6, 5)
    expected_logits = base_actor(state, train=False)
    expected_values = base_critic(state, train=False)
    rng_before = torch.get_rng_state().clone()
    critic0 = LocalHeadPPOCritic(base_critic)
    rng_after = torch.get_rng_state()
    critic1 = LocalHeadPPOCritic(PPOCritic(5, 8, 8))
    critic1.fc1, critic1.fc2 = critic0.fc1, critic0.fc2
    critic1.local_head.load_state_dict(critic0.local_head.state_dict())
    critic1.capture_initial_head()
    add(checks, "actor_exact_h4_unwrapped", torch.equal(base_actor(state, train=False), expected_logits), "exact")
    add(checks, "initial_critic_exact_h4", torch.equal(critic0(state, train=False), expected_values), "exact")
    add(checks, "head_copy_rng_isolated", torch.equal(rng_before, rng_after), "deepcopy")
    add(checks, "shared_critic_trunk", critic0.fc1 is critic1.fc1 and critic0.fc2 is critic1.fc2, "shared")
    add(checks, "distinct_scalar_heads", critic0.local_head is not critic1.local_head, "distinct")
    add(checks, "heads_initially_equal", torch.equal(critic0.local_head.weight, critic1.local_head.weight) and torch.equal(critic0.local_head.bias, critic1.local_head.bias), "exact copy")
    add(checks, "unique_critic_parameter_set", len(unique_parameters([critic0, critic1])) == 8, len(unique_parameters([critic0, critic1])))
    routed = routed_critic_forward(
        [critic0, critic1], state,
        torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int64), train=True,
    )
    add(checks, "routed_batch_shape", tuple(routed.shape) == (6, 1), tuple(routed.shape))

    candidate_source = (root / "agent/shared_local_critic_head_ppo.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h16_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h16.py").read_text(encoding="utf-8")
    entry_source = (root / "scripts/evaluate_dbh_h16_entry_gate.py").read_text(encoding="utf-8")
    source = candidate_source + runner_source + analyzer_source + entry_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "critic_reuses_h4_trunk", all(token in candidate_source for token in ("self.fc1 = base_critic.fc1", "self.fc2 = base_critic.fc2")), "H4 critic trunk")
    add(checks, "head_exact_copy", "copy.deepcopy(base_critic.out)" in candidate_source, "exact copy")
    add(checks, "actor_shared_directly", "agent.actor = leader.actor" in candidate_source, "exact shared actor")
    add(checks, "sample_routing_retained", "head_indices.append" in candidate_source and "routed_critic_forward(" in candidate_source, "intersection ranks")
    add(checks, "per_intersection_gae_before_pooling", "for index, agent in enumerate(self._linked_agents)" in candidate_source and "trajectory_gae(" in candidate_source, "separate GAE")
    add(checks, "global_advantage_normalization_unchanged", "advantage = (advantage - advantage.mean())" in candidate_source, "H4 normalization")
    add(checks, "h16_runtime_markers", all(token in candidate_source for token in ("LocalCriticHeadH16", "SharedLocalCriticHeadsPPOH16", "SharedLocalCriticHeadsPPOH16Diagnostic")), "diagnostics")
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
        "# H16 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "A PASS authorizes only the paired 300-step smoke. The local-critic-head",
        "entry gate must pass before frozen 50ep screening can start.",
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
            "- Both methods use identical fixed OD, route paths, Scheme A reward, and signal-phase actions.",
            "- H16 adds no behavior, graph, temporal, future, route, return, or outcome input.",
            "- The actor is exact H4; only scalar critic heads differ by intersection.",
            "- All heads copy the exact H4 output head before learning.",
            "- Smoke uses max_parallel=1; screening and confirmation are capped at two.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen H16 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h16_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H16 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
