import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from bhmtcrl.behavior import Composition
from bhmtcrl.config import load_config, project_path
from bhmtcrl.env import MixedAutonomyEnv, SignalAction

cfg = load_config(project_path("configs", "default.yaml"))
cfg["sim"]["end"] = 1200
cfg["sim"]["clearance"] = 100
env = MixedAutonomyEnv(cfg, composition=Composition(p_av=0.3, agg_share_hdv=0.212), seed=42)
env.reset()
for i in range(240):
    ph = np.full(len(env.net.tls_ids), (int(env.t) // 30) % 4)
    obs, r, done, info = env.step(SignalAction(phases=ph))
    v = info["info"].co2_kg
    if v < 0 or v > 300:
        vals = {e: env.conn.edge.getCO2Emission(e) for e in env.net.edges}
        worst = sorted(vals.items(), key=lambda kv: kv[1])[:3]
        best = sorted(vals.items(), key=lambda kv: -kv[1])[:3]
        print(f"t={env.t:.0f} co2={v:.2f} nveh={env._running} worst={worst} top={best}")
    if done:
        print("done at", env.t)
        break
env.close()
