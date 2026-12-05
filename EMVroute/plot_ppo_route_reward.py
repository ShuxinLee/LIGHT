
# -*- coding: utf-8 -*-
"""Plot PPO route episode return curve from ppo_route.log."""

from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

def parse_log(path: Path):
    eps, ret, ndec, tt, wt = [], [], [], [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.strip().split()
        if len(parts) < 7 or parts[0] != "pporoute":
            continue
        try:
            eps.append(int(parts[2]))
            ret.append(float(parts[3]))
            ndec.append(int(parts[4]))
            tt.append(float(parts[5]) if parts[5] != "nan" else float("nan"))
            wt.append(float(parts[6]) if parts[6] != "nan" else float("nan"))
        except Exception:
            continue
    return eps, ret, ndec, tt, wt

def moving_avg(x, w):
    if w <= 1:
        return x
    out, q, s = [], [], 0.0
    for v in x:
        q.append(v); s += v
        if len(q) > w:
            s -= q.pop(0)
        out.append(s / len(q))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="ppo_route.log")
    ap.add_argument("--smooth", type=int, default=20)
    ap.add_argument("--show_tt", action="store_true")
    args = ap.parse_args()

    p = Path(args.log)
    if not p.exists():
        raise SystemExit(f"log not found: {p}")

    eps, ret, ndec, tt, wt = parse_log(p)
    if not eps:
        raise SystemExit("no records parsed")

    plt.figure()
    plt.plot(eps, ret, label="episode return")
    plt.plot(eps, moving_avg(ret, args.smooth), label=f"return (MA{args.smooth})")
    plt.xlabel("episode")
    plt.ylabel("return (seconds)")
    plt.legend()
    plt.grid(True)
    plt.title("PPO Route Episode Return")

    if args.show_tt:
        plt.figure()
        plt.plot(eps, tt, label="EMV travel time")
        plt.plot(eps, moving_avg(tt, args.smooth), label=f"travel time (MA{args.smooth})")
        plt.xlabel("episode")
        plt.ylabel("seconds")
        plt.legend()
        plt.grid(True)
        plt.title("EMV Travel Time")

    plt.show()

if __name__ == "__main__":
    main()
