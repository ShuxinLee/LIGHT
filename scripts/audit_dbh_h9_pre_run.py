from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.utils import load_config
from scripts.run_dbh_h9_jobs import NETWORK, build_jobs


EXPECTED_HASHES = {
    "experiments/h9-synchronized-online-behavior-support/protocol.md": "A791ABA43AEBBD2EA11F890CECE0D87B5EFF31867BE8D994666B07DEF0338DF9",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml": "EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.vtype.xml": "B33731F3E6595391CF238C8EBABCEAB38ADD75AE5DBC6BCF15576E4B34B107F0",
    "data/behavior/changsha/behavior_vehicle_profiles.json": "A22485E52E0DD2273290AF6BC11E7D1429E2BD099E1377B33B5D6066DB8F3BB4",
}

CONFIG_EXPECTATIONS = {
    "smoke_redesign_h9_shared_ppo_lc": (1, False),
    "smoke_redesign_h9_shared_dbh_online_vtype_film_ppo": (1, True),
    "exp_redesign_h9_shared_ppo_lc": (50, False),
    "exp_redesign_h9_shared_dbh_online_vtype_film_ppo": (50, True),
    "confirm_redesign_h9_shared_ppo_lc": (200, False),
    "confirm_redesign_h9_shared_dbh_online_vtype_film_ppo": (200, True),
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

    route_audit = root / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous_route_equivalence_audit.md"
    route_text = route_audit.read_text(encoding="utf-8") if route_audit.exists() else ""
    add(checks, "route_equivalence_audit_pass", route_audit.exists() and "PASS" in route_text, route_audit)

    for name, (episodes, behavior_state) in CONFIG_EXPECTATIONS.items():
        path = root / "configs" / "tsc" / f"{name}.yml"
        add(checks, f"config_exists:{name}", path.exists(), path)
        if not path.exists():
            continue
        config, _, duplicate_errors = load_config(str(path))
        world = config["world"]
        h9 = config["redesign_h9"]
        add(checks, f"no_duplicate_yaml:{name}", not duplicate_errors, duplicate_errors)
        add(checks, f"episodes:{name}", config["trainer"]["episodes"] == episodes, config["trainer"]["episodes"])
        add(checks, f"behavior_state:{name}", world["behavior_state"]["enabled"] is behavior_state, world["behavior_state"]["enabled"])
        add(checks, f"offline_behavior_disabled:{name}", not world["behavior_data"]["enabled"], world["behavior_data"]["enabled"])
        add(checks, f"only_signal_control:{name}", world["only_signal_control"], world["only_signal_control"])
        add(checks, f"no_route_guidance:{name}", world["disable_route_guidance"], world["disable_route_guidance"])
        add(checks, f"no_reroute:{name}", world["disable_reroute"], world["disable_reroute"])
        add(checks, f"no_dynamic_assignment:{name}", world["disable_dynamic_assignment"], world["disable_dynamic_assignment"])
        add(checks, f"behavior_reward_off:{name}", not world["behavior_reward"]["enabled"], world["behavior_reward"]["enabled"])
        add(checks, f"controlled_upper_bound:{name}", h9["controlled_upper_bound"] and not h9["deployable_method_claim"], h9)
        add(checks, f"no_future:{name}", h9["future_data_allowed"] is False, h9["future_data_allowed"])
        add(checks, f"nonmutation:{name}", h9["state_mutation_allowed"] is False, h9["state_mutation_allowed"])
        for field in ("objective_changed", "action_changed", "reward_changed", "route_changed"):
            add(checks, f"{field}_false:{name}", h9[field] is False, h9[field])

    expected_jobs = {
        "smoke": (2, {171}, 1, 300),
        "screen": (6, {171, 172, 173}, 50, 3600),
        "confirm": (6, {181, 182, 183}, 200, 3600),
    }
    for mode, (count, seeds, episodes, steps) in expected_jobs.items():
        jobs, _ = build_jobs(root, mode)
        add(checks, f"job_count:{mode}", len(jobs) == count, len(jobs))
        add(checks, f"seeds:{mode}", {int(row["seed"]) for row in jobs} == seeds, sorted({int(row["seed"]) for row in jobs}))
        add(checks, f"episodes:{mode}", {int(row["episodes"]) for row in jobs} == {episodes}, {row["episodes"] for row in jobs})
        add(checks, f"steps:{mode}", {int(row["steps"]) for row in jobs} == {steps}, {row["steps"] for row in jobs})
        add(checks, f"typed_network:{mode}", all(row["network"] == NETWORK for row in jobs), NETWORK)
        for field in ("run_name", "prefix", "output_dir", "log_path"):
            values = [row[field] for row in jobs]
            add(checks, f"unique_{field}:{mode}", len(values) == len(set(values)), len(values))

    provider_source = (root / "utils/behavior/online_vtype_provider.py").read_text(encoding="utf-8")
    candidate_source = (root / "agent/shared_dbh_online_vtype_ppo.py").read_text(encoding="utf-8")
    forbidden_mutations = (
        "setRoute(", "rerouteTraveltime(", "changeTarget(", "vehicle.add(",
        "vehicle.remove(", "lane.set", "simulationStep(",
    )
    source = provider_source + candidate_source
    add(checks, "no_mutating_sumo_calls", not any(token in source for token in forbidden_mutations), forbidden_mutations)
    add(checks, "current_lane_read_present", "getLastStepVehicleIDs" in provider_source, "incoming-lane read")
    add(checks, "current_type_read_present", "getTypeID" in provider_source, "current vType read")
    add(checks, "h6_inheritance", "class SharedDBHOnlineVTypeFiLMPPOAgent(SharedDBHFiLMPPOAgent)" in candidate_source, "exact H6 subclass")
    add(checks, "h9_marker", "SharedDBHOnlineVTypeFiLMPPOH9" in candidate_source, "runtime marker")
    future_tokens = ("future_reward", "future_queue", "evaluation_metric", "return_target")
    add(checks, "no_future_target_tokens", not any(token in source for token in future_tokens), future_tokens)
    return all(passed for _, passed, _ in checks), checks


def write_report(path: Path, passed: bool, checks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H9 Pre-run Audit",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "H9 is a controlled information-support upper bound, not a deployable final method.",
        "A PASS here authorizes only the 300-step coverage probe and paired smoke.",
        "It does not authorize 50ep screening until the probe and smoke gates pass,",
        "and it does not authorize confirmation under any circumstance before screening.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        clean = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {clean} |")
    lines.extend([
        "",
        "## Frozen boundaries",
        "",
        "- Both paired methods use the same audited typed route with fixed OD, departures, and route paths.",
        "- Only the candidate reads current incoming-lane vType composition.",
        "- Signal action, Scheme A reward, H6 PPO architecture, and optimizer remain unchanged.",
        "- No route mutation, future information, behavior reward, or post-result seed selection is allowed.",
        "- Screening max_parallel is capped at 2; confirmation seeds remain frozen but unauthorized.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Audit frozen H9 entry conditions.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_summary/dbh_redesign_h9_pre_run/pre_run_audit.md",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    passed, checks = run_audit(root)
    output = root / args.output
    write_report(output, passed, checks)
    print(f"H9 pre-run audit: {'PASS' if passed else 'FAIL'} ({len(checks)} checks) -> {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()

