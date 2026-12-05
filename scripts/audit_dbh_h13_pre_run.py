from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.utils import load_config
from agent.shared_local_neighbor_ppo import build_frozen_neighbor_adjacency
from scripts.run_dbh_h13_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h13-local-neighborhood-context/protocol.md": "4B2649BFCE49C0E219A510C8FD67D98383CE685165DBAABB6003F0DBA86040F9",
    "outputs/behavior_signal_summary/dbh_redesign_h13_pre_run/hypothesis_selection.md": "16B48F5CAA5761FFC86CE29CA691A8FFA14BA4AFB552445C4582ADFEAE2A432E",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h13_shared_ppo_lc": (1, False),
    "smoke_redesign_h13_shared_local_neighbor_ppo": (1, True),
    "exp_redesign_h13_shared_ppo_lc": (50, False),
    "exp_redesign_h13_shared_local_neighbor_ppo": (50, True),
    "confirm_redesign_h13_shared_ppo_lc": (200, False),
    "confirm_redesign_h13_shared_local_neighbor_ppo": (200, True),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def add(checks, name, passed, detail):
    checks.append((name, bool(passed), str(detail)))


def _connected(adjacency) -> bool:
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for other in adjacency[node].nonzero()[0].tolist():
            if int(other) not in seen:
                seen.add(int(other))
                stack.append(int(other))
    return len(seen) == adjacency.shape[0]


def run_audit(root: Path):
    checks = []
    for relative, expected in EXPECTED_HASHES.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"frozen_hash:{relative}", actual == expected, actual)

    manifest_path = root / "experiments/h13-local-neighborhood-context/frozen_implementation_hashes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    for name, (episodes, neighbor_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        model = config["model"]
        h13 = config["redesign_h13"]
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"steps:{name}", config["trainer"]["steps"] == (300 if name.startswith("smoke_") else 3600), config["trainer"]["steps"])
        add(checks, f"test_steps:{name}", config["trainer"]["test_steps"] == (300 if name.startswith("smoke_") else 3600), config["trainer"]["test_steps"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"], world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"], world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"], world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"], world["disable_dynamic_assignment"])
        add(checks, f"behavior_state_off:{name}", not world["behavior_state"]["enabled"], world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", not world["behavior_reward"]["enabled"], world["behavior_reward"]["enabled"])
        add(checks, f"neighbor_flag:{name}", h13["local_neighbor_context"] is neighbor_enabled, h13["local_neighbor_context"])
        add(checks, f"parameter_sharing:{name}", h13["parameter_sharing"] is True, h13["parameter_sharing"])
        add(checks, f"pooled_rollouts:{name}", h13["pooled_rollouts"] is True, h13["pooled_rollouts"])
        add(checks, f"per_intersection_gae:{name}", h13["per_intersection_gae"] is True, h13["per_intersection_gae"])
        for field in ("behavior_input", "objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h13[field] is False, h13[field])
        if neighbor_enabled:
            add(checks, f"actor_neighbor_context:{name}", h13["actor_neighbor_context"] is True, h13["actor_neighbor_context"])
            add(checks, f"critic_neighbor_context:{name}", h13["critic_neighbor_context"] is True, h13["critic_neighbor_context"])
            add(checks, f"neighbor_aggregation:{name}", h13["neighbor_aggregation"] == "synchronized_degree_normalized_one_hop_mean", h13["neighbor_aggregation"])
            add(checks, f"model_neighbor_aggregation:{name}", model["h13_neighbor_aggregation"] == "synchronized_degree_normalized_one_hop_mean", model["h13_neighbor_aggregation"])
            add(checks, f"actor_columns_zero:{name}", float(h13["actor_neighbor_columns_initialization"]) == 0.0, h13["actor_neighbor_columns_initialization"])
            add(checks, f"critic_columns_zero:{name}", float(h13["critic_neighbor_columns_initialization"]) == 0.0, h13["critic_neighbor_columns_initialization"])
        else:
            add(checks, f"actor_neighbor_context_off:{name}", h13["actor_neighbor_context"] is False, h13["actor_neighbor_context"])
            add(checks, f"critic_neighbor_context_off:{name}", h13["critic_neighbor_context"] is False, h13["critic_neighbor_context"])
            add(checks, f"neighbor_aggregation_none:{name}", h13["neighbor_aggregation"] == "none", h13["neighbor_aggregation"])
        if name.startswith("smoke_"):
            add(checks, f"smoke_probe_update_interval:{name}", model["update_interval"] == 16, model["update_interval"])
        else:
            inherited_h4, _, _ = load_config(
                str(root / "configs/tsc/exp_redesign_h4_shared_ppo_lc.yml")
            )
            add(checks, f"formal_update_interval_unchanged:{name}", model["update_interval"] == inherited_h4["model"]["update_interval"], model["update_interval"])

    expected_jobs = {
        "smoke": (2, {251}, 1, 300),
        "screen": (6, {251, 252, 253}, 50, 3600),
        "confirm": (6, {261, 262, 263}, 200, 3600),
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

    roadnet = root / "data/raw_data/changsha4x4/changsha4x4.net.xml"
    import sumolib

    net = sumolib.net.readNet(str(roadnet))
    tls_ids = [item.getID() for item in net.getTrafficLights()]
    adjacency = build_frozen_neighbor_adjacency(
        SimpleNamespace(net=str(roadnet), intersection_ids=tls_ids)
    )
    degrees = adjacency.sum(axis=1).astype(int)
    add(checks, "topology_intersections_16", adjacency.shape == (16, 16), adjacency.shape)
    add(checks, "topology_edges_24", int(adjacency.sum() / 2) == 24, int(adjacency.sum() / 2))
    add(checks, "topology_symmetric", (adjacency == adjacency.T).all(), "symmetric")
    add(checks, "topology_no_self_loop", (adjacency.diagonal() == 0).all(), "zero diagonal")
    add(checks, "topology_degree_2_to_4", int(degrees.min()) == 2 and int(degrees.max()) == 4, degrees.tolist())
    add(checks, "topology_connected", _connected(adjacency), "one component")

    candidate_source = (root / "agent/shared_local_neighbor_ppo.py").read_text(encoding="utf-8")
    trainer_source = (root / "trainer/tsc_trainer.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h13_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h13.py").read_text(encoding="utf-8")
    entry_source = (root / "scripts/evaluate_dbh_h13_entry_gate.py").read_text(encoding="utf-8")
    source = candidate_source + trainer_source + runner_source + analyzer_source + entry_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "neighbor_mean_2d_and_3d", 'states.ndim not in (2, 3)' in candidate_source, "synchronized shapes")
    add(checks, "degree_normalized_mean", 'weights = adjacency / degrees' in candidate_source, "frozen mean")
    add(checks, "current_context_separate", "neighbor_state = degree_normalized_neighbor_mean" in candidate_source, "current state")
    add(checks, "next_context_separate", "neighbor_next_state = degree_normalized_neighbor_mean" in candidate_source, "next state")
    add(checks, "action_rollout_consistency_guard", "action/rollout neighbor context mismatch" in candidate_source, "max abs error")
    add(checks, "actor_reuses_h4_modules", all(token in candidate_source for token in ("self.fc1 = base_actor.fc1", "self.fc2 = base_actor.fc2", "self.out = base_actor.out")), "H4 actor path")
    add(checks, "critic_reuses_h4_modules", all(token in candidate_source for token in ("self.fc1 = base_critic.fc1", "self.fc2 = base_critic.fc2", "self.out = base_critic.out")), "H4 critic path")
    add(checks, "actor_neighbor_columns_zero", "nn.init.zeros_(self.neighbor_fc1.weight)" in candidate_source, "zero initialization")
    add(checks, "trainer_hook_candidate_only", 'getattr(self.agents[0], "prepare_joint_context", None)' in trainer_source, "optional hook")
    add(checks, "trainer_hook_all_action_paths", trainer_source.count("_prepare_joint_action_context(") == 4, trainer_source.count("_prepare_joint_action_context("))
    add(checks, "per_intersection_gae_before_pooling", "for index, agent in enumerate(linked):" in candidate_source and "trajectory_gae(" in candidate_source, "separate GAE")
    add(checks, "h13_runtime_marker", "SharedLocalNeighborPPOH13" in candidate_source, "candidate marker")
    add(checks, "neighbor_context_marker", "LocalNeighborContextH13" in candidate_source, "context marker")
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "smoke_requires_authorization", "--authorize_smoke" in runner_source, "explicit gate")
    add(checks, "screening_requires_authorization", "--authorize_screening" in runner_source, "explicit gate")
    add(checks, "confirmation_requires_authorization", "--authorize_confirmation" in runner_source, "explicit gate")
    add(checks, "parallel_cap_2", "max_parallel > 2" in runner_source, "frozen cap")
    add(checks, "screen_two_of_three", "queue_wins >= 2" in analyzer_source, "paired gate")
    add(checks, "confirmation_ten_percent", 'queue_improvement_mean_percent"] >= 10.0' in analyzer_source, "independent target")
    add(checks, "one_percent_guardrails", ">= -1.0" in analyzer_source, "travel/delay/throughput")
    add(checks, "entry_checks_consistency", "action_rollout_context_consistent" in entry_source, "action/rollout gate")
    add(checks, "entry_checks_actor_and_critic", "actor_neighbor_columns_learned" in entry_source and "critic_neighbor_columns_learned" in entry_source, "learned columns")
    prohibited_sources = ("future_reward", "future_queue", "evaluation_metric", "return_target", "route_choice")
    add(checks, "no_future_or_route_target_tokens", not any(token in source for token in prohibited_sources), prohibited_sources)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H13 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "A PASS authorizes only the paired 300-step smoke. The smoke entry gate",
        "must pass independently before the frozen 50ep screening can start.",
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
            "- Both methods use identical fixed OD, departures, route paths, Scheme A reward, and signal-phase actions.",
            "- H13 uses only same-time one-hop physical-neighbor lane-count states; no route or future outcome enters the model.",
            "- Existing H4 actor/critic modules are reused; added context columns initialize to zero.",
            "- Current and next contexts are separate, and GAE remains per intersection before pooling.",
            "- The optional trainer hook is inert for the H4 baseline.",
            "- Smoke uses max_parallel=1; screening and confirmation are capped at two.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit frozen H13 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h13_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H13 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
