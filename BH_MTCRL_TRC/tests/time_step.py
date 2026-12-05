import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from bhmtcrl.behavior import Composition
from bhmtcrl.config import load_config, project_path
from bhmtcrl.env import MixedAutonomyEnv, SignalAction

mode = sys.argv[1] if len(sys.argv) > 1 else "edge"
cfg = load_config(project_path("configs", "default.yaml"))
cfg["sim"]["end"] = 600
cfg["sim"]["clearance"] = 60
cfg["emission"]["mode"] = mode
env = MixedAutonomyEnv(cfg, composition=Composition(p_av=0.3, agg_share_hdv=0.212), seed=42)
env.profiler = {}
env.reset()
t0 = time.perf_counter()
while True:
    ph = np.full(len(env.net.tls_ids), (int(env.t) // 30) % 4)
    obs, r, done, info = env.step(SignalAction(phases=ph))
    if done:
        break
wall = time.perf_counter() - t0
print("mode", mode, "wall", round(wall, 2), "sim", env.t, "ms/s", round(wall / env.t * 1000, 2))
print({k: round(v, 2) for k, v in env.profiler.items()})
env.close()
