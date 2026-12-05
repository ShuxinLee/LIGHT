"""Smoke test: build the environment, run a fixed-time plan, report interval metrics."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from bhmtcrl.behavior import Composition
from bhmtcrl.config import load_config, project_path
from bhmtcrl.env import MixedAutonomyEnv, SignalAction


def fixed_time_phases(env, t):
    """Simple 4-phase rotation with the plan durations taken from the network."""
    info = env.net.tls[env.net.tls_ids[0]]
    durations = info.phase_durations or [30, 15, 30, 15]
    cycle = sum(durations) + 3 * len(durations)
    tt = t % cycle
    acc = 0.0
    for i, d in enumerate(durations):
        if tt < acc + d:
            return i
        acc += d + 3.0
    return 0


def main(duration=600, p_av=0.3, agg=0.212):
    cfg = load_config(project_path("configs", "default.yaml"))
    cfg["sim"]["end"] = duration
    cfg["sim"]["clearance"] = 300
    env = MixedAutonomyEnv(cfg, composition=Composition(p_av=p_av, agg_share_hdv=agg), seed=42)
    t0 = time.time()
    obs = env.reset()
    print("obs dim per agent", {k: v.shape for k, v in list(obs.items())[:2]})
    print("global state dim", env.global_state(obs).shape)
    print("route file", env.ensure_route_file())
    print("route meta", env.route_meta)
    done = False
    n = 0
    total_co2 = 0.0
    while not done:
        ph = fixed_time_phases(env, env.t)
        act = SignalAction(phases=np.full(len(env.net.tls_ids), ph))
        obs, r, done, info = env.step(act)
        total_co2 += info["info"].co2_kg
        n += 1
        if n % 20 == 0:
            print(f"t={env.t:.0f} co2={total_co2:.1f}kg q={info['info'].queue_total:.0f} "
                  f"run={info['info'].running} arr={info['info'].arrived} r={r:.3f}")
    wall = time.time() - t0
    print(f"steps={n} wall={wall:.1f}s sim={env.t:.0f} co2={total_co2:.1f}kg")
    print("trip stats", env.finalize())
    print("emission record total", env.accountant.record.to_dict()["total_co2_kg"])
    env.close()


if __name__ == "__main__":
    dur = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    main(dur)
