import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from bhmtcrl.behavior import Composition
from bhmtcrl.config import load_config, project_path
from bhmtcrl.env import MixedAutonomyEnv, SignalAction
import traci.constants as tc

cfg = load_config(project_path("configs", "default.yaml"))
cfg["sim"]["end"] = 800
cfg["sim"]["clearance"] = 50
env = MixedAutonomyEnv(cfg, composition=Composition(p_av=0.3, agg_share_hdv=0.212), seed=42)
env.reset()
for i in range(160):
    ph = np.full(len(env.net.tls_ids), (int(env.t) // 30) % 4)
    obs, r, done, info = env.step(SignalAction(phases=ph))
    res = env.conn.vehicle.getAllSubscriptionResults()
    vals = [(v.get(tc.VAR_CO2EMISSION, 0.0), k) for k, v in res.items()]
    vals.sort()
    if info["info"].co2_kg < 0:
        print("neg interval", env.t, info["info"].co2_kg, "min5", vals[:5], "max", vals[-1])
        break
    if i % 20 == 0:
        print(env.t, round(info["info"].co2_kg, 2), "min", vals[0][0], vals[0][1], "n", len(vals))
env.close()
