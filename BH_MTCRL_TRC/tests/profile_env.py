import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
from bhmtcrl.behavior import Composition
from bhmtcrl.config import load_config, project_path
from bhmtcrl.env import MixedAutonomyEnv, SignalAction

cfg = load_config(project_path("configs", "default.yaml"))
cfg["sim"]["end"] = 600
cfg["sim"]["clearance"] = 120
env = MixedAutonomyEnv(cfg, composition=Composition(p_av=0.3, agg_share_hdv=0.212), seed=42)
obs = env.reset()

prof = {}
def tick(name, t0):
    prof[name] = prof.get(name, 0.0) + (time.time() - t0)
    return time.time()

for i in range(120):
    t0 = time.time()
    ph = np.full(len(env.net.tls_ids), (int(env.t) // 30) % 4)
    act = SignalAction(phases=ph)
    env.signal.apply({tid: int(a) for tid, a in zip(env.net.tls_ids, ph)}, env.t)
    t0 = tick("apply", t0)
    last = {tid: env.signal.state_string(tid) for tid in env.net.tls_ids}
    for _ in range(5):
        env.signal.tick(1.0, env.t)
        for tid in env.net.tls_ids:
            s = env.signal.state_string(tid)
            if s != last[tid]:
                env.conn.trafficlight.setRedYellowGreenState(tid, s); last[tid] = s
        env.conn.simulationStep()
        env._register_departed()
        env._arrived += len(env.conn.simulation.getArrivedIDList())
        env.t += 1.0
        env._running = env.conn.vehicle.getIDCount()
    t0 = tick("simloop", t0)
    er = env.conn.edge.getAllSubscriptionResults()
    t0 = tick("edge_sub", t0)
    env._edge_cache = er
    env.signal_observation(edge_res=er)
    t0 = tick("observe", t0)
    env._reward(0.0, 0.0, 0.0)
    t0 = tick("reward", t0)

print({k: round(v, 3) for k, v in prof.items()})
print("total", round(sum(prof.values()), 2), "sim", env.t)
env.close()
