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
from agent.shared_phase_behavior_residual_ppo import (
    ControlOnlyPhaseBehaviorPPOCritic,
    PhaseBehaviorResidualPPOActor,
)
from common.utils import load_config
from scripts.run_dbh_h17_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h17-phase-conditioned-behavior-service/protocol.md": "BBD0CEE7F8085AAA952563A1DDFE6E6B81EC1CC59F799BD985464E68B6610811",
    "outputs/behavior_signal_summary/dbh_redesign_h17_pre_run/hypothesis_selection.md": "12607E58A8FDCD5869D9EE8F64E00C91E9277D263CAA7332BF5CEF921D3FC6F4",
    "literature/h17_phase_conditioned_behavior_service.md": "C09DDB14E530BCDCB8ACB88CA40BABE244715EDEF702D8CC3E2A0484322D2BF9",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml": "EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.vtype.xml": "B33731F3E6595391CF238C8EBABCEAB38ADD75AE5DBC6BCF15576E4B34B107F0",
    "data/behavior/changsha/behavior_vehicle_profiles.json": "A22485E52E0DD2273290AF6BC11E7D1429E2BD099E1377B33B5D6066DB8F3BB4",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous_route_equivalence_audit.md": "CC39386CEC6947EEF9056EBD863C33EB24E849E691564F34EF73F560DB92ED1A",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h17_shared_ppo_lc": (1, False),
    "smoke_redesign_h17_shared_phase_behavior_residual_ppo": (1, True),
    "exp_redesign_h17_shared_ppo_lc": (50, False),
    "exp_redesign_h17_shared_phase_behavior_residual_ppo": (50, True),
    "confirm_redesign_h17_shared_ppo_lc": (200, False),
    "confirm_redesign_h17_shared_phase_behavior_residual_ppo": (200, True),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def add(checks, name, passed, detail) -> None:
    checks.append((name, bool(passed), str(detail)))


def _copy_base(actor: PPOActor, candidate: PhaseBehaviorResidualPPOActor) -> None:
    candidate.fc1.load_state_dict(actor.fc1.state_dict())
    candidate.fc2.load_state_dict(actor.fc2.state_dict())
    candidate.out.load_state_dict(actor.out.state_dict())


def run_audit(root: Path):
    checks = []
    for relative, expected in EXPECTED_HASHES.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"frozen_hash:{relative}", actual == expected, actual)

    equivalence = root / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous_route_equivalence_audit.md"
    equivalence_text = equivalence.read_text(encoding="utf-8") if equivalence.exists() else ""
    add(checks, "route_equivalence_pass", "Decision: `PASS`" in equivalence_text, equivalence)
    add(checks, "route_vehicle_count_9310", "9310 / 9310" in equivalence_text, equivalence)
    add(checks, "route_edges_and_departures_unchanged", "Depart time and route edges unchanged: True" in equivalence_text, equivalence)

    manifest_path = root / "experiments/h17-phase-conditioned-behavior-service/frozen_implementation_hashes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    inherited_h4, _, _ = load_config(str(root / "configs/tsc/exp_redesign_h4_shared_ppo_lc.yml"))
    for name, (episodes, candidate) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world, model, h17 = config["world"], config["model"], config["redesign_h17"]
        trainer = config["trainer"]
        smoke = name.startswith("smoke_")
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", trainer["episodes"] == episodes, trainer["episodes"])
        add(checks, f"steps:{name}", trainer["steps"] == (300 if smoke else 3600), trainer["steps"])
        add(checks, f"test_steps:{name}", trainer["test_steps"] == (300 if smoke else 3600), trainer["test_steps"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"] is True, world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"] is True, world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"] is True, world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"] is True, world["disable_dynamic_assignment"])
        add(checks, f"behavior_data_off:{name}", world["behavior_data"]["enabled"] is False, world["behavior_data"]["enabled"])
        add(checks, f"behavior_state_off:{name}", world["behavior_state"]["enabled"] is False, world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", world["behavior_reward"]["enabled"] is False, world["behavior_reward"]["enabled"])
        add(checks, f"candidate_flag:{name}", h17["phase_behavior_residual"] is candidate, h17["phase_behavior_residual"])
        add(checks, f"behavior_input:{name}", h17["behavior_input"] is candidate, h17["behavior_input"])
        add(checks, f"critic_control_only:{name}", h17["critic_behavior_input"] is False, h17["critic_behavior_input"])
        for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h17[field] is False, h17[field])
        if candidate:
            add(checks, f"count_scale:{name}", model["h17_count_scale"] == 20.0, model["h17_count_scale"])
            add(checks, f"phase_hidden:{name}", model["h17_phase_hidden"] == 16, model["h17_phase_hidden"])
            add(checks, f"strict_types:{name}", model["h17_strict_unknown_types"] is True, model["h17_strict_unknown_types"])
            add(checks, f"current_step_source:{name}", h17["information_source"] == "current_phase_incoming_lane_vtype_counts", h17["information_source"])
            add(checks, f"read_only_provider:{name}", h17["provider_read_only"] is True, h17["provider_read_only"])
            add(checks, f"zero_final_layer:{name}", h17["residual_initialization"] == "exact_zero_final_layer", h17["residual_initialization"])
        if smoke:
            add(checks, f"smoke_update_interval:{name}", model["update_interval"] == 16, model["update_interval"])
        else:
            add(checks, f"formal_update_interval_unchanged:{name}", model["update_interval"] == inherited_h4["model"]["update_interval"], model["update_interval"])

    expected_jobs = {
        "smoke": (2, {331}, 1, 300),
        "screen": (6, {331, 332, 333}, 50, 3600),
        "confirm": (6, {341, 342, 343}, 200, 3600),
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

    torch.manual_seed(1717)
    control_dim, action_count = 9, 4
    base_actor = PPOActor(control_dim, action_count, 16, 12)
    base_critic = PPOCritic(control_dim, 16, 12)
    candidate_actor = PhaseBehaviorResidualPPOActor(control_dim, action_count, 16, 12, 16)
    candidate_critic = ControlOnlyPhaseBehaviorPPOCritic(control_dim, action_count, 16, 12)
    _copy_base(base_actor, candidate_actor)
    candidate_critic.load_state_dict(base_critic.state_dict())
    control = torch.randn(7, control_dim)
    phase_behavior = torch.randn(7, action_count * 4)
    augmented = torch.cat([control, phase_behavior], dim=1)
    base_logits = base_actor(control, train=False)
    candidate_logits = candidate_actor(augmented, train=False)
    add(checks, "initial_actor_exact_h4", torch.equal(base_logits, candidate_logits), "exact zero residual")
    add(checks, "initial_critic_exact_h4", torch.equal(base_critic(control, train=False), candidate_critic(augmented, train=False)), "control only")
    perm = torch.tensor([2, 0, 3, 1])
    permuted_behavior = phase_behavior.reshape(7, action_count, 4)[:, perm].reshape(7, -1)
    permuted_logits = candidate_actor(torch.cat([control, permuted_behavior], dim=1), train=False)
    add(checks, "initial_permutation_invariant_due_zero_residual", torch.equal(candidate_logits, permuted_logits), "exact")
    train_logits = candidate_actor(augmented, train=True)
    loss = train_logits[:, 0].mean()
    loss.backward()
    add(checks, "zero_head_gradient_nonzero", candidate_actor.phase_out.weight.grad is not None and float(candidate_actor.phase_out.weight.grad.abs().sum()) > 0.0, candidate_actor.phase_out.weight.grad)
    add(checks, "shared_phase_encoder_single_instance", sum(1 for name, _ in candidate_actor.named_modules() if name == "phase_hidden") == 1, "shared across actions")
    altered = augmented.clone()
    altered[:, control_dim:] += 100.0
    add(checks, "critic_behavior_independent", torch.equal(candidate_critic(augmented, train=False), candidate_critic(altered, train=False)), "exact")

    candidate_source = (root / "agent/shared_phase_behavior_residual_ppo.py").read_text(encoding="utf-8")
    provider_source = (root / "utils/behavior/phase_vtype_provider.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h17_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h17.py").read_text(encoding="utf-8")
    source = candidate_source + provider_source + runner_source + analyzer_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "provider_current_vehicle_ids", "getLastStepVehicleIDs" in provider_source, "current lane state")
    add(checks, "provider_current_vtype", "getTypeID" in provider_source, "strict type read")
    add(checks, "provider_no_outcome_reads", not any(token in provider_source for token in ("reward", "queue", "delay", "travel_time", "throughput")), "no outcomes")
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "smoke_requires_authorization", "--authorize_smoke" in runner_source, "explicit gate")
    add(checks, "screening_requires_authorization", "--authorize_screening" in runner_source, "explicit gate")
    add(checks, "confirmation_requires_authorization", "--authorize_confirmation" in runner_source, "explicit gate")
    add(checks, "parallel_cap_2", "max_parallel > 2" in runner_source, "frozen cap")
    add(checks, "screen_two_of_three", "queue_wins >= 2" in analyzer_source, "paired gate")
    add(checks, "confirmation_ten_percent", 'queue_improvement_mean_percent"] >= 10.0' in analyzer_source, "independent target")
    add(checks, "one_percent_guardrails", ">= -1.0" in analyzer_source, "travel/delay/throughput")
    add(checks, "partial_analysis_prohibited", "partial effectiveness analysis is prohibited" in analyzer_source, "complete six only")
    add(checks, "safe_harmful_regex", "action.*(?:space|error)" not in analyzer_source, "no diagnostic false positive")
    prohibited_sources = ("future_reward", "future_queue", "evaluation_metric", "return_target", "route_choice")
    add(checks, "no_future_or_route_target_tokens", not any(token in source for token in prohibited_sources), prohibited_sources)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H17 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "A PASS authorizes only the paired 300-step smoke. The mechanism and",
        "paired-smoke entry gate must pass before the frozen 50ep screen.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = str(detail).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend(
        [
            "",
            "## Frozen boundaries",
            "",
            "- The pair uses identical fixed OD, departures, route paths, vTypes, demand, reward, and signal-phase actions.",
            "- The candidate reads only current lane vehicle IDs and their frozen vType labels.",
            "- The H4 actor and critic are exact at initialization; behavior enters only a zero-initialized actor residual.",
            "- Smoke uses max_parallel=1; screening and confirmation are capped at two.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen H17 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h17_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H17 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
