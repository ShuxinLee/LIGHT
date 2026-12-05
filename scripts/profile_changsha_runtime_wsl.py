"""Profile Changsha4x4 WSL runtime without changing training semantics.

The profiler runs a short manual TSC loop for selected configs and times the
major runtime stages. It does not modify action, observation, reward formulas,
or BHA-DDQN network structure.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Iterable, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = ROOT / "outputs/behavior_signal_summary/changsha_wsl_runtime_profile.csv"
DEFAULT_SUMO_HOME = "/usr/share/sumo"


class Timer:
    def __init__(self) -> None:
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, name: str, elapsed: float) -> None:
        self.total[name] += float(elapsed)
        self.count[name] += 1

    def timed(self, name: str, func: Callable, *args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            self.add(name, time.perf_counter() - start)


def register_config(config_path: Path, prefix: str, interface_name: str) -> Dict:
    from utils.logger import load_config
    from common import interface

    config, _ = load_config(str(config_path))
    world_cfg = config.get("world", {})
    command = {
        "thread_num": 1,
        "ngpu": "0",
        "prefix": prefix,
        "seed": world_cfg.get("seed", 42),
        "debug": False,
        "interface": interface_name,
        "delay_type": "apx",
        "task": "tsc",
        "agent": config_path.stem,
        "world": "sumo",
        "network": world_cfg.get("network", "changsha4x4"),
        "dataset": "onfly",
    }
    config["command"] = command
    config.setdefault("trainer", {})
    config["trainer"]["episodes"] = 1
    config["trainer"]["steps"] = 300
    config["trainer"]["test_steps"] = 0
    config["trainer"]["test_when_train"] = False

    interface.Command_Setting_Interface(config)
    interface.Logger_param_Interface(config)
    interface.World_YAML_param_Interface(config)
    interface.World_param_Interface(config)
    interface.Logger_path_Interface(config)
    os.makedirs(interface.Logger_path_Interface.path, exist_ok=True)
    interface.Trainer_param_Interface(config)
    interface.ModelAgent_param_Interface(config)
    return config


def close_world(world) -> None:
    try:
        if getattr(world, "interface_flag", False):
            import libsumo

            libsumo.close()
        else:
            import traci

            traci.close()
    except Exception:
        pass


def wrap_behavior_provider(world, timer: Timer) -> None:
    provider = getattr(world, "behavior_provider", None)
    if provider is None or not hasattr(provider, "get_behavior"):
        return
    original = provider.get_behavior

    def timed_get_behavior(*args, **kwargs):
        return timer.timed("behavior_provider_query", original, *args, **kwargs)

    provider.get_behavior = timed_get_behavior


def wrap_replay_buffers(agents, timer: Timer) -> None:
    for agent in agents:
        buffer = getattr(agent, "replay_buffer", None)
        if buffer is None:
            continue
        if hasattr(buffer, "append"):
            original_append = buffer.append

            def timed_append(item, _original=original_append):
                return timer.timed("replay_buffer_add", _original, item)

            buffer.append = timed_append
        if hasattr(buffer, "sample"):
            original_sample = buffer.sample

            def timed_sample(batch_size, _original=original_sample):
                return timer.timed("replay_buffer_sample", _original, batch_size)

            buffer.sample = timed_sample


def create_world_and_agents(config: Dict, timer: Timer):
    import task  # noqa: F401
    import trainer  # noqa: F401
    import agent  # noqa: F401
    import dataset  # noqa: F401
    from common.registry import Registry
    from common.metrics import Metrics
    from environment import TSCEnv

    world_cls = Registry.mapping["world_mapping"]["sumo"]
    world = timer.timed(
        "world_init",
        world_cls,
        os.path.join("configs", "sim", config["command"]["network"] + ".cfg"),
        config["command"]["thread_num"],
        interface=config["command"]["interface"],
    )
    wrap_behavior_provider(world, timer)
    agent_cls = Registry.mapping["model_mapping"][config["command"]["agent"]]
    agents = []
    first_agent = timer.timed("agent_init", agent_cls, world, 0)
    agents.append(first_agent)
    num_agent = int(len(world.intersections) / first_agent.sub_agents)
    for rank in range(1, num_agent):
        agents.append(timer.timed("agent_init", agent_cls, world, rank))
    wrap_replay_buffers(agents, timer)
    metric = Metrics(["rewards", "queue", "delay"], ["real avg travel time", "throughput"], world, agents)
    env = TSCEnv(world, agents, metric)
    return world, agents, metric, env


def run_profile(config_name: str, config_path: Path, interface_name: str, steps: int) -> List[Dict]:
    from common.registry import Registry

    timer = Timer()
    total_start = time.perf_counter()
    config = register_config(config_path, "runtime_profile_" + config_name, interface_name)
    world, agents, metric, env = create_world_and_agents(config, timer)
    action_interval = int(Registry.mapping["trainer_mapping"]["setting"].param["action_interval"])
    learning_start = int(Registry.mapping["trainer_mapping"]["setting"].param["learning_start"])
    update_model_rate = int(Registry.mapping["trainer_mapping"]["setting"].param["update_model_rate"])
    update_target_rate = int(Registry.mapping["trainer_mapping"]["setting"].param["update_target_rate"])
    total_decision_num = 0
    decisions = 0
    model_updates = 0
    try:
        metric.clear()
        timer.timed("world_reset", world.reset)
        last_obs = timer.timed("observation_generator", lambda: [ag.get_ob() for ag in agents])
        for ag in agents:
            timer.timed("agent_reset", ag.reset)

        i = 0
        while i < steps:
            if i % action_interval == 0:
                last_phase = timer.timed("phase_generator", lambda: np.stack([ag.get_phase() for ag in agents]))
                if total_decision_num > learning_start:
                    actions = []
                    for idx, ag in enumerate(agents):
                        actions.append(
                            timer.timed(
                                "agent_action_inference",
                                ag.get_action,
                                last_obs[idx],
                                last_phase[idx],
                                False,
                            )
                        )
                    actions = np.stack(actions)
                else:
                    actions = timer.timed("agent_action_inference", lambda: np.stack([ag.sample() for ag in agents]))
                actions_prob = []
                for idx, ag in enumerate(agents):
                    actions_prob.append(
                        timer.timed("agent_action_prob", ag.get_action_prob, last_obs[idx], last_phase[idx])
                    )

                rewards_list = []
                for _ in range(action_interval):
                    timer.timed("world_step_sumo", world.step, actions.flatten())
                    obs = timer.timed("observation_generator", lambda: [ag.get_ob() for ag in agents])
                    rewards = timer.timed("reward_generator", lambda: [ag.get_reward() for ag in agents])
                    i += 1
                    rewards_list.append(np.stack(rewards))
                    if i >= steps:
                        break
                rewards = np.mean(rewards_list, axis=0)
                timer.timed("metrics_update", metric.update, rewards)

                cur_phase = timer.timed("phase_generator", lambda: np.stack([ag.get_phase() for ag in agents]))
                dones = [False] * len(agents)
                for idx, ag in enumerate(agents):
                    timer.timed(
                        "replay_buffer_add",
                        ag.remember,
                        last_obs[idx],
                        last_phase[idx],
                        actions[idx],
                        actions_prob[idx],
                        rewards[idx],
                        obs[idx],
                        cur_phase[idx],
                        dones[idx],
                        "profile_{}_{}".format(i, ag.id),
                    )
                total_decision_num += 1
                decisions += 1
                last_obs = obs

            if (
                total_decision_num > learning_start
                and total_decision_num % update_model_rate == update_model_rate - 1
            ):
                timer.timed("model_update", lambda: np.stack([ag.train() for ag in agents]))
                model_updates += len(agents)
            if (
                total_decision_num > learning_start
                and total_decision_num % update_target_rate == update_target_rate - 1
            ):
                timer.timed("target_update", lambda: [ag.update_target_network() for ag in agents])

        timer.timed("logging_file_io", metric.real_average_travel_time)
        timer.timed("logging_file_io", metric.rewards)
        timer.timed("logging_file_io", metric.queue)
        timer.timed("logging_file_io", metric.delay)
        timer.timed("logging_file_io", metric.throughput)
    finally:
        close_world(world)
    total_elapsed = time.perf_counter() - total_start

    rows = []
    for stage in sorted(timer.total):
        total = timer.total[stage]
        count = timer.count[stage]
        rows.append(
            {
                "experiment": config_name,
                "config": str(config_path),
                "interface": interface_name,
                "steps": steps,
                "decisions": decisions,
                "model_updates": model_updates,
                "stage": stage,
                "total_seconds": total,
                "call_count": count,
                "avg_seconds": total / count if count else 0.0,
                "runtime_seconds": total_elapsed,
                "percent_runtime": 100.0 * total / total_elapsed if total_elapsed else 0.0,
            }
        )
    rows.append(
        {
            "experiment": config_name,
            "config": str(config_path),
            "interface": interface_name,
            "steps": steps,
            "decisions": decisions,
            "model_updates": model_updates,
            "stage": "TOTAL",
            "total_seconds": total_elapsed,
            "call_count": 1,
            "avg_seconds": total_elapsed,
            "runtime_seconds": total_elapsed,
            "percent_runtime": 100.0,
        }
    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--interface", default="traci")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    os.environ.setdefault("SUMO_HOME", DEFAULT_SUMO_HOME)
    tools = Path(os.environ["SUMO_HOME"]) / "tools"
    if tools.exists():
        sys.path.append(str(tools))
    os.chdir(ROOT)

    configs = [
        (
            "DQN",
            ROOT / "configs/tsc/exp_changsha_gpu_formal_main_preflight_3_dqn_signal_only.yml",
        ),
        (
            "BHA-DDQN",
            ROOT / "configs/tsc/exp_changsha_gpu_formal_main_preflight_6_bha_ddqn_full.yml",
        ),
    ]
    all_rows: List[Dict] = []
    for name, config_path in configs:
        all_rows.extend(run_profile(name, config_path, args.interface, args.steps))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment",
        "config",
        "interface",
        "steps",
        "decisions",
        "model_updates",
        "stage",
        "total_seconds",
        "call_count",
        "avg_seconds",
        "runtime_seconds",
        "percent_runtime",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"profile_output={output_path}", flush=True)
    for row in all_rows:
        if row["stage"] in {"TOTAL", "world_step_sumo", "observation_generator", "reward_generator", "model_update", "behavior_provider_query"}:
            print(row, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
