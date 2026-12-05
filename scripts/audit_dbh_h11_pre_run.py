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
from scripts.run_dbh_h11_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h11-causal-temporal-delta-state/protocol.md": "9CFAE52E4EE4E8B58C4E6B351B456CCC8B4E8A65580647C1B14F375D3CE20446",
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/raw_data/changsha4x4/changsha4x4.rou.xml": "FBA83CF0154868A6BBF4C01808B349EDF5DCB079AC681579F76EABAF4145670D",
}
CONFIG_EXPECTATIONS = {
    "smoke_redesign_h11_shared_ppo_lc": (1, False),
    "smoke_redesign_h11_shared_temporal_delta_ppo": (1, True),
    "exp_redesign_h11_shared_ppo_lc": (50, False),
    "exp_redesign_h11_shared_temporal_delta_ppo": (50, True),
    "confirm_redesign_h11_shared_ppo_lc": (200, False),
    "confirm_redesign_h11_shared_temporal_delta_ppo": (200, True),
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

    manifest_path = root / "experiments/h11-causal-temporal-delta-state/frozen_implementation_hashes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    add(checks, "implementation_manifest_present", bool(manifest), manifest_path)
    for relative, expected in manifest.items():
        path = root / relative
        actual = digest(path) if path.exists() else "MISSING"
        add(checks, f"implementation_hash:{relative}", actual == expected, actual)

    for name, (episodes, delta_enabled) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        h11 = config["redesign_h11"]
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"], world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"], world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"], world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"], world["disable_dynamic_assignment"])
        add(checks, f"behavior_state_off:{name}", not world["behavior_state"]["enabled"], world["behavior_state"]["enabled"])
        add(checks, f"behavior_reward_off:{name}", not world["behavior_reward"]["enabled"], world["behavior_reward"]["enabled"])
        add(checks, f"delta_flag:{name}", h11["temporal_delta_state"] is delta_enabled, h11["temporal_delta_state"])
        for field in ("behavior_input", "objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h11[field] is False, h11[field])
        if name.startswith("smoke_"):
            add(checks, f"smoke_probe_update_interval:{name}", config["model"]["update_interval"] == 16, config["model"]["update_interval"])
            add(checks, f"formal_interval_unchanged:{name}", h11["formal_update_interval_unchanged"] is True, h11["formal_update_interval_unchanged"])
        if delta_enabled:
            add(checks, f"delta_scale:{name}", float(h11["delta_scale"]) == 20.0, h11["delta_scale"])
            add(checks, f"delta_clip:{name}", h11["delta_clip"] == [-1.0, 1.0], h11["delta_clip"])
            add(checks, f"initial_delta_zero:{name}", float(h11["episode_initial_delta"]) == 0.0, h11["episode_initial_delta"])
            add(checks, f"actor_temporal_input:{name}", h11["actor_temporal_input"] is True, h11["actor_temporal_input"])
            add(checks, f"critic_temporal_input:{name}", h11["critic_temporal_input"] is True, h11["critic_temporal_input"])
            add(checks, f"temporal_columns_zero:{name}", float(h11["temporal_columns_initialization"]) == 0.0, h11["temporal_columns_initialization"])

    expected_jobs = {
        "smoke": (2, {211}, 1, 300),
        "screen": (6, {211, 212, 213}, 50, 3600),
        "confirm": (6, {221, 222, 223}, 200, 3600),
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

    candidate_source = (root / "agent/shared_temporal_delta_ppo.py").read_text(encoding="utf-8")
    runner_source = (root / "scripts/run_dbh_h11_jobs.py").read_text(encoding="utf-8")
    analyzer_source = (root / "scripts/summarize_dbh_h11.py").read_text(encoding="utf-8")
    source = candidate_source + runner_source + analyzer_source
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    add(checks, "causal_delta_formula", "(current_array - previous_array) / float(scale)" in candidate_source, "one-step difference")
    add(checks, "frozen_scale_guard", 'float(scale) != 20.0' in candidate_source, "scale 20.0")
    add(checks, "frozen_clip", "-1.0, 1.0" in candidate_source, "bounded delta")
    add(checks, "episode_reset", "self._previous_lane_count = None" in candidate_source, "no cross-episode history")
    add(checks, "action_time_cache", "_cached_action_delta" in candidate_source, "old-logp alignment")
    add(checks, "next_state_causal_delta", "next_lane_count, current, self.delta_scale" in candidate_source, "x_(t+1)-x_t")
    add(checks, "history_advanced_after_buffer", "self._previous_lane_count = current.copy()" in candidate_source, "advance after remember")
    add(checks, "actor_columns_zero", "nn.init.zeros_(self.delta_fc1.weight)" in candidate_source, "actor logical columns")
    add(checks, "critic_temporal_class", "class TemporalDeltaPPOCritic" in candidate_source, "critic receives delta")
    add(checks, "h11_marker", "SharedTemporalDeltaPPOH11" in candidate_source, "runtime marker")
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "smoke_requires_authorization", "--authorize_smoke" in runner_source, "explicit gate")
    add(checks, "screening_requires_authorization", "--authorize_screening" in runner_source, "explicit gate")
    add(checks, "confirmation_requires_authorization", "--authorize_confirmation" in runner_source, "explicit gate")
    add(checks, "parallel_cap_2", "max_parallel > 2" in runner_source, "frozen cap")
    add(checks, "screen_two_of_three", "queue_wins >= 2" in analyzer_source, "paired gate")
    add(checks, "confirmation_ten_percent", 'queue_improvement_mean_percent"] >= 10.0' in analyzer_source, "independent target")
    add(checks, "one_percent_guardrails", '>= -1.0' in analyzer_source, "travel/delay/throughput")
    prohibited_sources = ("future_reward", "future_queue", "evaluation_metric", "return_target", "route_choice")
    add(checks, "no_future_or_route_target_tokens", not any(token in source for token in prohibited_sources), prohibited_sources)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H11 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "A PASS authorizes only the paired 300-step temporal probe and smoke. The",
        "smoke entry gate must pass independently before 50ep screening can start.",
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
            "- Only the candidate appends the causal one-step lane-count delta to actor and critic inputs.",
            "- Existing H4 parameters initialize identically; temporal columns initialize to zero.",
            "- Smoke alone uses update_interval=16 to exercise one optimizer update; formal configs retain the inherited interval.",
            "- No behavior input, route mutation, future outcome, or evaluation metric enters H11.",
            "- Smoke uses max_parallel=1; screening and confirmation are capped at two.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit frozen H11 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h11_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H11 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
