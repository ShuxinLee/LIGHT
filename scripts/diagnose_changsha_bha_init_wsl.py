"""Diagnose WSL BHA-DDQN initialization memory and timing.

This script does not train. It records RSS/CUDA memory after each init step so
the WSL GPU smoke bottleneck can be localized without changing algorithm,
action, observation, or reward logic.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMO_HOME = "/usr/share/sumo"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def rss_mb() -> float:
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / 1024.0 / 1024.0
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value) / 1024.0


def cuda_mb(kind: str) -> float:
    if not torch.cuda.is_available():
        return 0.0
    if kind == "allocated":
        return torch.cuda.memory_allocated() / 1024.0 / 1024.0
    return torch.cuda.memory_reserved() / 1024.0 / 1024.0


class StepLogger:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def log(self, step_name: str) -> None:
        elapsed = time.perf_counter() - self.start
        print(
            "step_name={}; elapsed_seconds={:.3f}; rss_mb={:.3f}; "
            "cuda_allocated_mb={:.3f}; cuda_reserved_mb={:.3f}".format(
                step_name,
                elapsed,
                rss_mb(),
                cuda_mb("allocated"),
                cuda_mb("reserved"),
            ),
            flush=True,
        )


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def register_config(config_path: Path, logger: StepLogger):
    from utils.logger import load_config
    from common import interface

    config, _ = load_config(str(config_path))
    world_cfg = config.get("world", {})
    command = {
        "thread_num": 1,
        "ngpu": "0",
        "prefix": "diagnose_changsha_bha_init_wsl",
        "seed": world_cfg.get("seed", 42),
        "debug": True,
        "interface": world_cfg.get("interface", "traci"),
        "delay_type": "apx",
        "task": "tsc",
        "agent": config_path.stem,
        "world": "sumo",
        "network": world_cfg.get("network", "changsha4x4"),
        "dataset": "onfly",
    }
    config["command"] = command
    logger.log("read_gpu_bha_config")

    interface.Command_Setting_Interface(config)
    interface.Logger_param_Interface(config)
    interface.World_YAML_param_Interface(config)
    interface.World_param_Interface(config)
    interface.Logger_path_Interface(config)
    os.makedirs(interface.Logger_path_Interface.path, exist_ok=True)
    interface.Trainer_param_Interface(config)
    interface.ModelAgent_param_Interface(config)
    logger.log("registry_configured")
    return config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_steps", default="diagnose_only")
    args = parser.parse_args()

    os.environ.setdefault("SUMO_HOME", DEFAULT_SUMO_HOME)
    tools = Path(os.environ["SUMO_HOME"]) / "tools"
    if tools.exists():
        sys.path.append(str(tools))
    os.chdir(ROOT)

    logger = StepLogger()
    logger.log("script_start")

    import task  # noqa: F401
    import trainer  # noqa: F401
    import agent  # noqa: F401
    import dataset  # noqa: F401
    from common.registry import Registry
    from generator import CustomRewardGenerator, IntersectionPhaseGenerator, LaneVehicleGenerator
    from utils.behavior.behavior_loader import BehaviorLoader
    from utils.behavior.behavior_provider import BehaviorProvider

    logger.log("import_project_modules")

    config_path = Path(args.config)
    config = register_config(config_path, logger)
    behavior_cfg = config.get("world", {}).get("behavior_data", {})
    style_file = ROOT / str(behavior_cfg.get("style_distribution_file", ""))
    mapping_file = ROOT / str(behavior_cfg.get("intersection_mapping_file", ""))
    print(f"behavior_style_distribution_file={style_file}", flush=True)
    print(f"behavior_intersection_mapping_file={mapping_file}", flush=True)
    if style_file.exists():
        print(
            f"style_file_size_mb={style_file.stat().st_size / 1024 / 1024:.3f}; "
            f"estimated_rows={count_lines(style_file)}",
            flush=True,
        )
    if mapping_file.exists():
        print(
            f"mapping_file_size_kb={mapping_file.stat().st_size / 1024:.3f}; "
            f"mapping_rows={count_lines(mapping_file)}",
            flush=True,
        )
    logger.log("checked_behavior_paths")

    loader = BehaviorLoader(str(style_file))
    behavior_frame = loader.load()
    print(f"behavior_loader_rows={len(behavior_frame)}", flush=True)
    logger.log("initialized_behavior_loader")

    provider = BehaviorProvider.from_config(behavior_cfg)
    print(
        f"behavior_provider_index_size={len(provider._index)}; "
        f"mapping_size={len(provider.mapping.mapping)}",
        flush=True,
    )
    logger.log("initialized_behavior_provider")
    del loader, behavior_frame, provider
    gc.collect()
    logger.log("released_standalone_behavior_objects")

    world_cls = Registry.mapping["world_mapping"]["sumo"]
    world = world_cls(
        os.path.join("configs", "sim", config["command"]["network"] + ".cfg"),
        config["command"]["thread_num"],
        interface=config["command"]["interface"],
    )
    logger.log("initialized_world")

    first_inter = world.intersections[0]
    ob_generator = LaneVehicleGenerator(world, first_inter, ["lane_count"], in_only=True, average=None)
    phase_generator = IntersectionPhaseGenerator(world, first_inter, ["phase"], targets=["cur_phase"], negative=False)
    reward_generator = CustomRewardGenerator(world, first_inter, scheme="scheme_a")
    print(
        f"first_intersection={first_inter.id}; ob_length={ob_generator.ob_length}",
        flush=True,
    )
    logger.log("initialized_generators")

    agent_cls = Registry.mapping["model_mapping"][config["command"]["agent"]]
    bha_agent = agent_cls(world, 0)
    print(f"agent_class={bha_agent.__class__.__name__}; device={getattr(bha_agent, 'device', None)}", flush=True)
    logger.log("initialized_bha_agent")

    world.reset()
    bha_agent.reset()
    logger.log("reset_world_and_agent")

    obs = bha_agent.get_ob()
    phase = bha_agent.get_phase()
    action = bha_agent.get_action(obs, phase, test=True)
    reward = reward_generator.generate()
    print(
        f"obs_shape={getattr(obs, 'shape', None)}; phase_shape={getattr(phase, 'shape', None)}; "
        f"action={action}; reward={reward}",
        flush=True,
    )
    logger.log("action_inference_once")

    try:
        if getattr(world, "interface_flag", False):
            import libsumo

            libsumo.close()
        else:
            import traci

            traci.close()
    except Exception as exc:
        print(f"close_world_warning={exc}", flush=True)
    logger.log("script_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
