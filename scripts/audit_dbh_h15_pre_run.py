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
from agent.shared_local_adapter_ppo import (
    LocalAdapterPPOActor, LocalAdapterPPOCritic,
    routed_forward, unique_parameters,
)
from common.utils import load_config
from scripts.run_dbh_h15_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h15-partial-parameter-sharing/protocol.md": "D6B6555E970B9E054C4A13289C9AC515958690A6280370EE92AF8F869A7DFA42",
    "outputs/behavior_signal_summary/dbh_redesign_h15_pre_run/hypothesis_selection.md": "D990325CB44B069172E2D704C4DD103730C448EA596761362372321EA5C0FC25",
    "literature/h15_partial_parameter_sharing.md": "3330B96E2E0B054733401E5571D7DEAE0ED0794250F0302F714AAD816B250C52",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h15_shared_ppo_lc": (1, False),
    "smoke_redesign_h15_shared_local_adapter_ppo": (1, True),
    "exp_redesign_h15_shared_ppo_lc": (50, False),
    "exp_redesign_h15_shared_local_adapter_ppo": (50, True),
    "confirm_redesign_h15_shared_ppo_lc": (200, False),
    "confirm_redesign_h15_shared_local_adapter_ppo": (200, True),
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

    manifest_path = root / "experiments/h15-partial-parameter-sharing/frozen_implementation_hashes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    inherited_h4, _, _ = load_config(
        str(root / "configs/tsc/exp_redesign_h4_shared_ppo_lc.yml")
    )
    for name, (episodes, adapter_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world, model, h15 = config["world"], config["model"], config["redesign_h15"]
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
        add(checks, f"local_adapter_flag:{name}", h15["local_adapters"] is adapter_enabled, h15["local_adapters"])
        add(checks, f"behavior_input_false:{name}", h15["behavior_input"] is False, h15["behavior_input"])
        for field in ("pooled_rollouts", "per_intersection_gae"):
            add(checks, f"{field}:{name}", h15[field] is True, h15[field])
        for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h15[field] is False, h15[field])
        if adapter_enabled:
            add(checks, f"actor_adapter:{name}", h15["actor_local_adapter"] is True, h15["actor_local_adapter"])
            add(checks, f"critic_adapter:{name}", h15["critic_local_adapter"] is True, h15["critic_local_adapter"])
            add(checks, f"rank4:{name}", h15["adapter_rank"] == 4 and model["h15_adapter_rank"] == 4, h15["adapter_rank"])
            add(checks, f"zero_output:{name}", float(h15["adapter_output_initialization"]) == 0.0, h15["adapter_output_initialization"])
            add(checks, f"no_adapter_bias:{name}", h15["adapter_bias"] is False, h15["adapter_bias"])
            add(checks, f"sixteen_adapters:{name}", h15["distinct_actor_adapters"] == 16 and h15["distinct_critic_adapters"] == 16, "16+16")
            add(checks, f"no_agent_id_observation:{name}", h15["agent_id_observation"] is False, h15["agent_id_observation"])
        if smoke:
            add(checks, f"smoke_update_interval:{name}", model["update_interval"] == 16, model["update_interval"])
        else:
            add(checks, f"formal_update_interval_unchanged:{name}", model["update_interval"] == inherited_h4["model"]["update_interval"], model["update_interval"])

    expected_jobs = {
        "smoke": (2, {291}, 1, 300),
        "screen": (6, {291, 292, 293}, 50, 3600),
        "confirm": (6, {301, 302, 303}, 200, 3600),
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

    torch.manual_seed(1515)
    base_actor = PPOActor(5, 3, 8, 8)
    base_critic = PPOCritic(5, 8, 8)
    state = torch.randn(6, 5)
    expected_logits = base_actor(state, train=False)
    expected_values = base_critic(state, train=False)
    rng_before = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        actor0 = LocalAdapterPPOActor(base_actor, rank=4)
        critic0 = LocalAdapterPPOCritic(base_critic, rank=4)
        actor1 = LocalAdapterPPOActor(PPOActor(5, 3, 8, 8), rank=4)
        critic1 = LocalAdapterPPOCritic(PPOCritic(5, 8, 8), rank=4)
    rng_after = torch.get_rng_state()
    actor1.fc1, actor1.fc2, actor1.out = actor0.fc1, actor0.fc2, actor0.out
    critic1.fc1, critic1.fc2, critic1.out = critic0.fc1, critic0.fc2, critic0.out
    add(checks, "initial_actor_exact_h4", torch.equal(actor0(state, train=False), expected_logits), "exact")
    add(checks, "initial_critic_exact_h4", torch.equal(critic0(state, train=False), expected_values), "exact")
    add(checks, "adapter_rng_isolated", torch.equal(rng_before, rng_after), "fork_rng")
    add(checks, "actor_up_zero", float(actor0.local_adapter.up.weight.detach().norm()) == 0.0, "zero")
    add(checks, "critic_up_zero", float(critic0.local_adapter.up.weight.detach().norm()) == 0.0, "zero")
    add(checks, "shared_actor_modules", actor0.fc1 is actor1.fc1 and actor0.fc2 is actor1.fc2 and actor0.out is actor1.out, "shared")
    add(checks, "shared_critic_modules", critic0.fc1 is critic1.fc1 and critic0.fc2 is critic1.fc2 and critic0.out is critic1.out, "shared")
    add(checks, "distinct_actor_adapters", actor0.local_adapter is not actor1.local_adapter, "distinct")
    add(checks, "distinct_critic_adapters", critic0.local_adapter is not critic1.local_adapter, "distinct")
    add(checks, "unique_actor_parameter_set", len(unique_parameters([actor0, actor1])) == 10, len(unique_parameters([actor0, actor1])))
    routed = routed_forward(
        [actor0, actor1], state,
        torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int64), 3, train=True,
    )
    add(checks, "routed_batch_shape", tuple(routed.shape) == (6, 3), tuple(routed.shape))

    candidate_source = (root / "agent/shared_local_adapter_ppo.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h15_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h15.py").read_text(encoding="utf-8")
    entry_source = (root / "scripts/evaluate_dbh_h15_entry_gate.py").read_text(encoding="utf-8")
    source = candidate_source + runner_source + analyzer_source + entry_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "actor_reuses_h4_modules", all(token in candidate_source for token in ("self.fc1 = base_actor.fc1", "self.fc2 = base_actor.fc2", "self.out = base_actor.out")), "H4 actor path")
    add(checks, "critic_reuses_h4_modules", all(token in candidate_source for token in ("self.fc1 = base_critic.fc1", "self.fc2 = base_critic.fc2", "self.out = base_critic.out")), "H4 critic path")
    add(checks, "rank4_frozen", 'adapter_rank != 4' in candidate_source, "rank guard")
    add(checks, "output_projection_zero", "nn.init.zeros_(self.up.weight)" in candidate_source, "zero initialization")
    add(checks, "sample_routing_retained", "adapter_indices.append" in candidate_source and "routed_forward(" in candidate_source, "intersection indices")
    add(checks, "per_intersection_gae_before_pooling", "for index, agent in enumerate(self._linked_agents)" in candidate_source and "trajectory_gae(" in candidate_source, "separate GAE")
    add(checks, "h15_runtime_markers", all(token in candidate_source for token in ("LocalAdapterH15", "SharedLocalAdapterPPOH15", "SharedLocalAdapterPPOH15Diagnostic")), "diagnostics")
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
        "# H15 Pre-run Audit", "", f"Overall: **{'PASS' if passed else 'FAIL'}**", "",
        "A PASS authorizes only the paired 300-step smoke. The local-adapter",
        "entry gate must pass before the frozen 50ep screening can start.", "",
        "| Check | Status | Detail |", "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend([
        "", "## Frozen boundaries", "",
        "- Both methods use identical fixed OD, route paths, Scheme A reward, and signal-phase actions.",
        "- H15 adds no behavior, graph, temporal, future, route, return, or outcome input.",
        "- Actor and critic trunks remain shared; each intersection has one rank-4 local residual adapter.",
        "- Zero-initialized output projections preserve exact H4 outputs before learning.",
        "- Smoke uses max_parallel=1; formal screening and confirmation are capped at two.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen H15 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h15_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H15 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
