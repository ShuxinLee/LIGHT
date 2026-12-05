"""Prepare Changsha algorithm-screening configs and compatibility reports.

Stage 5G is a configuration/smoke-preparation step. This script writes
screening YAML files and read-only reports. It does not change algorithm logic,
action spaces, observations, rewards, or completed formal results.
"""

from __future__ import annotations

import csv
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "configs" / "experiments_behavior_signal_changsha_algorithm_screening"
TSC_DIR = ROOT / "configs" / "tsc"
OUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening"

STYLE_FILE = "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv"
MAPPING_FILE = "data/behavior/changsha/intersection_grid_mapping.csv"
SIM_START = "2023-09-08 18:30:00"


CANDIDATES = [
    {
        "idx": 1,
        "name": "DQN+BS",
        "slug": "dqn_bs",
        "agent": "dqn",
        "base_config": "configs/tsc/dqn.yml",
        "behavior_state": True,
        "smoke_ready": True,
        "requires_global_state": False,
        "requires_graph": False,
        "blocking_issue": "",
    },
    {
        "idx": 2,
        "name": "PPO/IPPO",
        "slug": "ppo",
        "agent": "ppo",
        "base_config": "configs/tsc/ppo.yml",
        "behavior_state": False,
        "smoke_ready": True,
        "requires_global_state": False,
        "requires_graph": False,
        "blocking_issue": "",
    },
    {
        "idx": 3,
        "name": "PPO/IPPO+BS",
        "slug": "ppo_bs",
        "agent": "ppo",
        "base_config": "configs/tsc/ppo.yml",
        "behavior_state": True,
        "smoke_ready": True,
        "requires_global_state": False,
        "requires_graph": False,
        "blocking_issue": "",
    },
    {
        "idx": 4,
        "name": "MAPPO",
        "slug": "mappo",
        "agent": "mappo",
        "base_config": "configs/tsc/mappo.yml",
        "behavior_state": False,
        "smoke_ready": True,
        "requires_global_state": True,
        "requires_graph": False,
        "blocking_issue": "",
    },
    {
        "idx": 5,
        "name": "MAPPO+BS",
        "slug": "mappo_bs",
        "agent": "mappo",
        "base_config": "configs/tsc/mappo.yml",
        "behavior_state": True,
        "smoke_ready": True,
        "requires_global_state": True,
        "requires_graph": False,
        "blocking_issue": "",
    },
    {
        "idx": 6,
        "name": "CoLight",
        "slug": "colight",
        "agent": "colight",
        "base_config": "configs/tsc/colight.yml",
        "behavior_state": False,
        "smoke_ready": False,
        "requires_global_state": False,
        "requires_graph": True,
        "blocking_issue": "Requires graph adjacency and torch_scatter-compatible CoLight setup; keep pending in Stage 5G.",
    },
    {
        "idx": 7,
        "name": "CoLight+BS",
        "slug": "colight_bs",
        "agent": "colight",
        "base_config": "configs/tsc/colight.yml",
        "behavior_state": True,
        "smoke_ready": False,
        "requires_global_state": False,
        "requires_graph": True,
        "blocking_issue": "Requires graph adjacency and behavior-state dimension check inside CoLight; keep pending in Stage 5G.",
    },
    {
        "idx": 8,
        "name": "PressLight",
        "slug": "presslight",
        "agent": "presslight",
        "base_config": "configs/tsc/presslight.yml",
        "behavior_state": False,
        "smoke_ready": True,
        "requires_global_state": False,
        "requires_graph": False,
        "blocking_issue": "",
    },
    {
        "idx": 9,
        "name": "PressLight+BS",
        "slug": "presslight_bs",
        "agent": "presslight",
        "base_config": "configs/tsc/presslight.yml",
        "behavior_state": True,
        "smoke_ready": True,
        "requires_global_state": False,
        "requires_graph": False,
        "blocking_issue": "",
    },
]


def common_yaml(candidate: dict, episodes: int, steps: int, test_steps: int, seed: int) -> str:
    behavior_state_enabled = "true" if candidate["behavior_state"] else "false"
    config_name = f"{'smoke_' if episodes == 1 else 'exp_'}screen_{candidate['idx']}_{candidate['slug']}"
    model_name = candidate["agent"]
    base_config = candidate["base_config"]
    is_smoke = episodes == 1
    is_off_policy = candidate["agent"] in {"dqn", "presslight", "colight"}
    # Smoke tests are connectivity checks. Off-policy learners may otherwise
    # sample before replay buffers contain batch_size records in a 300-step run.
    smoke_update_disabled = is_smoke and is_off_policy
    if smoke_update_disabled:
        buffer_size = 1024
        learning_start = 999999
        update_model_rate = 999999
        update_target_rate = 999999
    elif candidate["agent"] == "dqn":
        buffer_size = 20000
        learning_start = 2000
        update_model_rate = 4
        update_target_rate = 1000
    elif candidate["agent"] == "presslight":
        buffer_size = 5000
        learning_start = 1000
        update_model_rate = 1
        update_target_rate = 10
    else:
        buffer_size = 1024
        learning_start = 0
        update_model_rate = 1
        update_target_rate = 10
    # Behavior reward is intentionally disabled in this screening round because
    # 200ep diagnostics showed reward-scale instability.
    return dedent(
        f"""\
        includes:
          - {base_config}

        world:
          seed: {seed}
          network: changsha4x4
          interface: libsumo
          only_signal_control: true
          disable_route_guidance: true
          disable_emv_injection: true
          disable_emv_preemption: true
          behavior_data:
            enabled: true
            style_distribution_file: {STYLE_FILE}
            intersection_mapping_file: {MAPPING_FILE}
            simulation_start_time: '{SIM_START}'
            time_bin_minutes: 15
            default_behavior: uniform
          behavior_state:
            enabled: {behavior_state_enabled}
            features:
              - calm_share
              - neutral_share
              - aggressive_share
              - behavior_entropy
            normalize_entropy: true
          behavior_reward:
            enabled: false

        model:
          name: {model_name}
          phase: false
          one_hot: true
          gamma: 0.99
          grad_clip: 0.5
          epsilon: 1.0
          epsilon_decay: 0.995
          epsilon_min: 0.05
          learning_rate: 0.001
          vehicle_max: 1
          batch_size: 64
          hidden_dim: 128
          update_interval: 64
          ppo_epochs: 4
          clip_range: 0.2
          entropy_coef: 0.01
          value_coef: 0.5
          global_critic: {str(candidate['requires_global_state']).lower()}
          use_gpu: true
          device: cuda
          diagnostics:
            q_value_logging: false
            td_error_logging: false
            action_distribution_logging: false
            phase_switching_frequency_logging: false

        trainer:
          episodes: {episodes}
          steps: {steps}
          test_steps: {test_steps}
          test_when_train: false
          buffer_size: {buffer_size}
          action_interval: 10
          learning_start: {learning_start}
          update_model_rate: {update_model_rate}
          update_target_rate: {update_target_rate}
          yellow_length: 3

        logger:
          log_dir: logger
          replay_dir: replay
          data_dir: dataset
          save_rate: 999
          attention: false
          get_attention: false

        screening:
          config_name: {config_name}
          algorithm_name: "{candidate['name']}"
          smoke_ready: {str(candidate['smoke_ready']).lower()}
          smoke_update_disabled: {str(smoke_update_disabled).lower()}
          blocking_issue: "{candidate['blocking_issue']}"
        """
    )


def write_configs() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    TSC_DIR.mkdir(parents=True, exist_ok=True)
    for candidate in CANDIDATES:
        exp_name = f"exp_screen_{candidate['idx']}_{candidate['slug']}.yml"
        smoke_name = f"smoke_screen_{candidate['idx']}_{candidate['slug']}.yml"
        (EXP_DIR / exp_name).write_text(common_yaml(candidate, 50, 3600, 3600, 42), encoding="utf-8")
        (EXP_DIR / smoke_name).write_text(common_yaml(candidate, 1, 300, 300, 42), encoding="utf-8")
        (TSC_DIR / exp_name).write_text(f"includes:\n  - configs/experiments_behavior_signal_changsha_algorithm_screening/{exp_name}\n", encoding="utf-8")
        (TSC_DIR / smoke_name).write_text(f"includes:\n  - configs/experiments_behavior_signal_changsha_algorithm_screening/{smoke_name}\n", encoding="utf-8")


def write_compatibility() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in CANDIDATES:
        base_config = ROOT / c["base_config"]
        supports_cuda = c["agent"] in {"dqn", "ppo", "mappo"}
        if c["agent"] == "presslight":
            supports_cuda = False  # Existing PressLight does not explicitly move torch modules to cuda.
        rows.append(
            {
                "algorithm_name": c["name"],
                "base_config_found": base_config.exists() and base_config.stat().st_size > 0,
                "supports_multi_intersection": True,
                "supports_cuda": supports_cuda,
                "supports_libsumo": True,
                "supports_discrete_phase_action": True,
                "behavior_state_compatible": c["behavior_state"] or c["agent"] in {"dqn", "ppo", "mappo", "presslight"},
                "requires_global_state": c["requires_global_state"],
                "requires_graph": c["requires_graph"],
                "smoke_ready": c["smoke_ready"],
                "blocking_issue": c["blocking_issue"],
                "fix_needed": "pending graph/torch_scatter setup" if c["requires_graph"] else ("cuda device support optional for PressLight" if c["agent"] == "presslight" else ""),
            }
        )
    with (OUT_DIR / "algorithm_behavior_compatibility_check.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    write_configs()
    write_compatibility()
    print(f"[OK] wrote configs to {EXP_DIR} and {TSC_DIR}")
    print(f"[OK] wrote {OUT_DIR / 'algorithm_behavior_compatibility_check.csv'}")


if __name__ == "__main__":
    main()
