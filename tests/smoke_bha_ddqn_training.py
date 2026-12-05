"""Three-layer BHA-DDQN smoke test.

Layer 1 checks imports and configuration. Layer 2 checks BHA-DDQN network,
action selection, and Double DQN target computation without SUMO. Layer 3 runs
an ultra-short SUMO training only when optional runtime dependencies exist.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from typing import List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SUMO_HOME_CANDIDATES = (
    Path(r"D:\SUMO\sumo-1.23.1"),
    Path(r"D:\SUMO\sumo-1.16.0"),
    Path(r"D:\SUMO\sumo-1.11.0"),
)


def ok(message: str) -> None:
    print("[OK]", message)


def skip(message: str) -> None:
    print("[SKIP]", message)


def fail(message: str) -> None:
    print("[FAIL]", message)
    raise SystemExit(1)


def load_bha_module():
    module_name = "bha_ddqn_smoke_module"
    module_path = ROOT / "agent" / "bha_ddqn.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_args(agent: str, network: str = "sumo1x1") -> Namespace:
    return Namespace(
        task="tsc",
        agent=agent,
        world="sumo",
        network=network,
        prefix="smoke",
        seed=0,
        debug=True,
        interface="libsumo",
        delay_type="apx",
        thread_num=1,
        ngpu="0",
        dataset="onfly",
    )


def import_config_smoke() -> Tuple[object, dict]:
    bha_module = load_bha_module()
    from common.registry import Registry
    from utils.behavior.observation import append_behavior_features_to_observation
    from utils.behavior.reward import apply_behavior_reward
    from utils.logger import build_config

    config = build_config(build_args("behavior_signal_bha_ddqn"))[0]
    smoke_config = build_config(build_args("behavior_signal_bha_ddqn_smoke"))[0]

    if "bha_ddqn" not in Registry.mapping["model_mapping"]:
        fail("bha_ddqn is not registered")
    if "behavior_signal_bha_ddqn" not in Registry.mapping["model_mapping"]:
        fail("behavior_signal_bha_ddqn is not registered")
    if "behavior_signal_bha_ddqn_smoke" not in Registry.mapping["model_mapping"]:
        fail("behavior_signal_bha_ddqn_smoke is not registered")
    if not (ROOT / "configs" / "tsc" / "behavior_signal_bha_ddqn_smoke.yml").exists():
        fail("behavior_signal_bha_ddqn_smoke.yml is missing")

    world_cfg = smoke_config["world"]
    checks = {
        "only_signal_control": world_cfg.get("only_signal_control") is True,
        "disable_route_guidance": world_cfg.get("disable_route_guidance") is True,
        "behavior_state.enabled": world_cfg["behavior_state"]["enabled"] is True,
        "behavior_reward.enabled": world_cfg["behavior_reward"]["enabled"] is True,
        "model.name": smoke_config["model"]["name"] == "bha_ddqn",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        fail("smoke config checks failed: {}".format(", ".join(failed)))

    base_obs = [1.0, 2.0, 3.0]
    appended = append_behavior_features_to_observation(
        base_obs,
        "missing",
        0,
        behavior_provider=None,
        config={
            "behavior_data": {"enabled": True},
            "behavior_state": world_cfg["behavior_state"],
        },
    )
    if len(appended) != len(base_obs) + 4:
        fail("behavior_state did not add 4 observation dimensions")
    adjusted = apply_behavior_reward(
        -10.0,
        {"aggressive_share": 0.5, "behavior_entropy": 1.0},
        {"behavior_data": {"enabled": True}, "behavior_reward": world_cfg["behavior_reward"]},
    )
    if adjusted >= -10.0:
        fail("behavior_reward did not amplify a negative congestion reward")

    ok("import/config smoke passed")
    return bha_module, smoke_config


def agent_smoke(bha_module) -> None:
    import torch

    input_dim = 12
    behavior_dim = 4
    action_dim = 3
    net = bha_module.BHADDQNNet(
        input_dim=input_dim + behavior_dim,
        output_dim=action_dim,
        behavior_dim=behavior_dim,
        hidden_size=32,
        behavior_hidden_size=8,
    )
    obs = torch.zeros(2, input_dim + behavior_dim)
    q_values = net(obs)
    if q_values.shape != (2, action_dim):
        fail("BHA-DDQN q_values shape is {}".format(tuple(q_values.shape)))
    traffic_obs, behavior_obs = bha_module.split_behavior_observation(obs, behavior_dim)
    if traffic_obs.shape[-1] != input_dim or behavior_obs.shape[-1] != behavior_dim:
        fail("BHA-DDQN observation split returned wrong shape")

    actions = q_values.argmax(dim=1)
    if actions.shape != (2,):
        fail("action selection shape is {}".format(tuple(actions.shape)))

    targets = bha_module.compute_double_dqn_target(
        net,
        net,
        obs,
        torch.zeros(2),
        torch.zeros(2),
        gamma=0.99,
    )
    if targets.shape != (2,):
        fail("Double DQN target shape is {}".format(tuple(targets.shape)))
    ok("agent/network smoke passed")


def normalize_sumo_home(path_text: str) -> Path:
    path = Path(path_text)
    if path.name.lower() in {"tools", "bin"}:
        return path.parent
    return path


def find_sumo_home() -> Optional[Path]:
    sumo_home = os.environ.get("SUMO_HOME", "")
    if sumo_home:
        env_home = normalize_sumo_home(sumo_home)
        if (env_home / "bin" / "sumo.exe").exists():
            return env_home
    for candidate in SUMO_HOME_CANDIDATES:
        if (candidate / "bin" / "sumo.exe").exists():
            return candidate
    return None


def configure_sumo_paths(sumo_home: Path) -> None:
    os.environ["SUMO_HOME"] = str(sumo_home)
    bin_path = str(sumo_home / "bin")
    tools_path = str(sumo_home / "tools")
    if tools_path not in sys.path:
        sys.path.append(tools_path)
    pythonpath_parts = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if tools_path not in pythonpath_parts:
        os.environ["PYTHONPATH"] = tools_path + os.pathsep + os.environ.get("PYTHONPATH", "")
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if bin_path not in path_parts:
        os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")


def dependency_status() -> List[str]:
    missing = []
    sumo_home = find_sumo_home()
    if sumo_home is None:
        missing.append(
            "SUMO_HOME is not set to a valid installation and no candidate SUMO path was found"
        )
    else:
        configure_sumo_paths(sumo_home)
        print("[OK] using SUMO_HOME={}".format(sumo_home))
    for module_name in ("gym", "sumolib", "traci", "libsumo"):
        code = "import importlib, sys; importlib.import_module(sys.argv[1])"
        completed = subprocess.run(
            [sys.executable, "-c", code, module_name],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            env=os.environ.copy(),
        )
        if completed.returncode != 0:
            stderr = " ".join(completed.stderr.strip().split())
            detail = stderr[:240] if stderr else "return code {}".format(completed.returncode)
            missing.append("{} ({})".format(module_name, detail))
    return missing


def training_smoke() -> None:
    missing = dependency_status()
    if missing:
        skip("SUMO training smoke skipped; missing dependencies: {}".format("; ".join(missing)))
        return

    command = [
        sys.executable,
        "run.py",
        "-t",
        "tsc",
        "-a",
        "behavior_signal_bha_ddqn_smoke",
        "-w",
        "sumo",
        "-n",
        "sumo1x1",
        "--interface",
        "libsumo",
        "--thread_num",
        "1",
        "--prefix",
        "smoke",
        "--debug",
        "True",
    ]
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    print(completed.stdout)
    if completed.returncode != 0:
        fail("SUMO training smoke failed with exit code {}".format(completed.returncode))
    ok("SUMO training smoke passed")


def main() -> None:
    bha_module, _ = import_config_smoke()
    agent_smoke(bha_module)
    training_smoke()
    print("[DONE] BHA-DDQN smoke script completed")


if __name__ == "__main__":
    main()
