"""One-episode smoke test for the learning stack (short horizon)."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bhmtcrl.config import load_config  # noqa: E402
from bhmtcrl.trainer import Trainer   # noqa: E402


def main(algo="bh_mtcrl", end=900, episodes=2):
    cfg = load_config("configs/default.yaml")
    cfg["sim"]["end"] = end
    cfg["sim"]["clearance"] = 300
    cfg["emission"]["mode"] = "edge"
    tr = Trainer(cfg, algo=algo, seed=7, tag="_smoke")
    print("agents", tr.n_agents, "state", tr.state_dim, "route_feat", tr.route_feat_dim,
          "k", tr.k, "m", tr.m)
    t0 = time.time()
    tr.train(episodes, save_every=0)
    ev = tr.evaluate(1)
    print("eval", {k: round(v, 3) for k, v in ev.items() if isinstance(v, float)})
    print("total wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bh_mtcrl",
         int(sys.argv[2]) if len(sys.argv) > 2 else 900,
         int(sys.argv[3]) if len(sys.argv) > 3 else 2)
