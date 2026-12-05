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
from scripts.run_dbh_h12_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h12-centralized-critic-global-context/protocol.md": "D2F8BC90CA442C9A0215F8CF45849367E632F4040CE2B2648A49F2CD344A35EF",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h12_shared_ppo_lc": (1, False),
    "smoke_redesign_h12_shared_centralized_critic_ppo": (1, True),
    "exp_redesign_h12_shared_ppo_lc": (50, False),
    "exp_redesign_h12_shared_centralized_critic_ppo": (50, True),
    "confirm_redesign_h12_shared_ppo_lc": (200, False),
    "confirm_redesign_h12_shared_centralized_critic_ppo": (200, True),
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

    manifest_path = (
        root
        / "experiments/h12-centralized-critic-global-context/frozen_implementation_hashes.json"
    )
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

    for name, (episodes, centralized) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        model = config["model"]
        h12 = config["redesign_h12"]
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"steps:{name}", config["trainer"]["steps"] == (300 if name.startswith("smoke_") else 3600), config["trainer"]["steps"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"], world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"], world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"], world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"], world["disable_dynamic_assignment"])
        add(checks, f"behavior_state_off:{name}", not world["behavior_state"]["enabled"], world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", not world["behavior_reward"]["enabled"], world["behavior_reward"]["enabled"])
        add(checks, f"centralized_flag:{name}", h12["centralized_critic"] is centralized, h12["centralized_critic"])
        add(checks, f"parameter_sharing:{name}", h12["parameter_sharing"] is True, h12["parameter_sharing"])
        add(checks, f"pooled_rollouts:{name}", h12["pooled_rollouts"] is True, h12["pooled_rollouts"])
        add(checks, f"per_intersection_gae:{name}", h12["per_intersection_gae"] is True, h12["per_intersection_gae"])
        for field in (
            "actor_global_context",
            "behavior_input",
            "objective_changed",
            "action_changed",
            "reward_changed",
            "route_changed",
        ):
            add(checks, f"{field}_false:{name}", h12[field] is False, h12[field])
        if centralized:
            add(checks, f"critic_global_context:{name}", h12["critic_global_context"] is True, h12["critic_global_context"])
            add(checks, f"global_aggregation:{name}", h12["global_aggregation"] == "synchronized_elementwise_mean", h12["global_aggregation"])
            add(checks, f"model_global_aggregation:{name}", model["h12_global_aggregation"] == "synchronized_elementwise_mean", model["h12_global_aggregation"])
            add(checks, f"global_columns_zero:{name}", float(h12["critic_global_columns_initialization"]) == 0.0, h12["critic_global_columns_initialization"])
        else:
            add(checks, f"critic_global_context_off:{name}", h12["critic_global_context"] is False, h12["critic_global_context"])
            add(checks, f"global_aggregation_none:{name}", h12["global_aggregation"] == "none", h12["global_aggregation"])
        if name.startswith("smoke_"):
            add(checks, f"smoke_probe_update_interval:{name}", model["update_interval"] == 16, model["update_interval"])

    expected_jobs = {
        "smoke": (2, {231}, 1, 300),
        "screen": (6, {231, 232, 233}, 50, 3600),
        "confirm": (6, {241, 242, 243}, 200, 3600),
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

    candidate_source = (root / "agent/shared_centralized_critic_ppo.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h12_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h12.py").read_text(encoding="utf-8")
    entry_source = (root / "scripts/evaluate_dbh_h12_entry_gate.py").read_text(encoding="utf-8")
    source = candidate_source + runner_source + analyzer_source + entry_source
    forbidden_mutations = (
        "setRoute(",
        "rerouteTraveltime(",
        "changeTarget(",
        "vehicle.add(",
        "vehicle.remove(",
        "lane.set",
        "simulationStep(",
    )
    add(checks, "synchronized_shape_guard", "states.ndim != 3" in candidate_source, "[N,T,D] required")
    add(checks, "synchronized_elementwise_mean", "return states.mean(dim=0)" in candidate_source, "mean over linked intersections")
    add(checks, "equal_linked_rollout_guard", "len(set(lengths)) != 1" in candidate_source, "same rollout index")
    add(checks, "current_context_separate", "global_state = synchronized_global_mean(states_by_agent)" in candidate_source, "current state only")
    add(checks, "next_context_separate", "global_next_state = synchronized_global_mean(next_states_by_agent)" in candidate_source, "next state only")
    add(checks, "critic_reuses_h4_local_modules", all(token in candidate_source for token in ("self.fc1 = base_critic.fc1", "self.fc2 = base_critic.fc2", "self.out = base_critic.out")), "H4 local critic path")
    add(checks, "critic_global_columns_zero", "nn.init.zeros_(self.global_fc1.weight)" in candidate_source, "zero-initialized added columns")
    add(checks, "actor_local_only", "actor_states.append(state)" in candidate_source and "self.actor(actor_state[batch], train=True)" in candidate_source, "no global actor input")
    add(checks, "per_intersection_gae_before_pooling", "for index, agent in enumerate(linked):" in candidate_source and "trajectory_gae(" in candidate_source, "separate GAE")
    add(checks, "h12_runtime_marker", "SharedCentralizedCriticPPOH12" in candidate_source, "candidate marker")
    add(checks, "global_context_marker", "GlobalContextH12" in candidate_source, "context audit marker")
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "smoke_requires_authorization", "--authorize_smoke" in runner_source, "explicit gate")
    add(checks, "screening_requires_authorization", "--authorize_screening" in runner_source, "explicit gate")
    add(checks, "confirmation_requires_authorization", "--authorize_confirmation" in runner_source, "explicit gate")
    add(checks, "parallel_cap_2", "max_parallel > 2" in runner_source, "frozen cap")
    add(checks, "screen_two_of_three", "queue_wins >= 2" in analyzer_source, "paired gate")
    add(checks, "confirmation_ten_percent", 'queue_improvement_mean_percent"] >= 10.0' in analyzer_source, "independent target")
    add(checks, "one_percent_guardrails", ">= -1.0" in analyzer_source, "travel/delay/throughput")
    add(checks, "entry_checks_actor_isolation", "actor_local_only" in entry_source, "actor gate")
    add(checks, "entry_checks_global_learning", "critic_global_columns_learned" in entry_source, "global-column gate")
    prohibited_sources = (
        "future_reward",
        "future_queue",
        "evaluation_metric",
        "return_target",
        "route_choice",
    )
    add(checks, "no_future_or_route_target_tokens", not any(token in source for token in prohibited_sources), prohibited_sources)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H12 Pre-run Audit",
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
            "- Both methods use identical fixed OD, departures, route paths, Scheme A reward, and signal-phase action space.",
            "- The candidate actor is the exact H4 local actor and never receives the global context.",
            "- The candidate critic receives `[s_i^t, g^t]`, where `g^t` is the synchronized elementwise mean across 16 linked intersections.",
            "- Existing H4 critic modules are reused; only the added global first-layer columns initialize to zero.",
            "- Current and next contexts are built separately, and GAE is computed per intersection before pooling.",
            "- Smoke alone uses `update_interval=16` symmetrically to exercise an update; formal settings remain inherited and unchanged.",
            "- No behavior input, route mutation, future outcome, or evaluation metric enters H12.",
            "- Smoke uses `max_parallel=1`; screening and confirmation are capped at two.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit frozen H12 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h12_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H12 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
