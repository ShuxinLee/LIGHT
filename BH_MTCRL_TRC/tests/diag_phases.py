"""Diagnose the realised phase durations of a signal policy."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bhmtcrl.config import load_config  # noqa: E402
from bhmtcrl.trainer import Trainer      # noqa: E402


def main(algo="max_pressure", end=900):
    cfg = load_config("configs/default.yaml")
    cfg["sim"]["end"] = end
    cfg["sim"]["clearance"] = 200
    cfg["emission"]["mode"] = "edge"
    tr = Trainer(cfg, algo=algo, seed=0, tag="_diag")
    env = tr.env
    obs = tr.mask_obs(env.reset())
    changes = defaultdict(list)
    last = {}
    done = False
    qs = []
    while not done:
        masks = env.signal_masks()
        if tr.flags.signal_learning:
            phases, _, _ = tr.signal_policy.act(obs, masks, env.net.tls_ids, True)
        elif tr.flags.signal_baseline == "fixed":
            phases = tr.fixed_time.act(env, env.t).phases
        else:
            phases = tr.mp_phases(masks)
        obs, r, done, info = env.step(__import__("bhmtcrl.env", fromlist=["SignalAction"]).SignalAction(phases))
        obs = tr.mask_obs(obs)
        qs.append(info["info"].queue_total)
        for i, tid in enumerate(env.net.tls_ids):
            if last.get(tid) != phases[i]:
                changes[tid].append((env.t, int(phases[i])))
                last[tid] = phases[i]
    env.finalize()
    durs = []
    for tid, seq in changes.items():
        for (t0, p0), (t1, p1) in zip(seq[:-1], seq[1:]):
            durs.append(t1 - t0)
    print("switches per TLS", {k: len(v) for k, v in list(changes.items())[:6]})
    print("duration histogram", Counter([int(d // 5 * 5) for d in durs]).most_common(12))
    print("mean duration", np.mean(durs), "median", np.median(durs), "n", len(durs))
    print("queue trace", [round(np.mean(qs[i:i + 20]), 1) for i in range(0, len(qs), 20)])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "max_pressure",
         int(sys.argv[2]) if len(sys.argv) > 2 else 900)
