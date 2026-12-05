"""Validate the joint counterfactual critic against actual SUMO branches.

For each sampled routing epoch t_j the episode is replayed from the same seed
(hence the same fleet, the same departures and the same random draws) and, from
t_j onward, one of four action combinations is executed:

    11  learned route  + learned signal
    10  learned route  + reference signal (max pressure)
    01  reference route (eco-routing) + learned signal
    00  reference route + reference signal

The realised return from t_j is compared with the joint critic's prediction at
the branch state.  Reported: MAE, RMSE, Spearman rank correlation across the
four combinations, and the sign agreement of the interaction term
I = Q11 - Q10 - Q01 + Q00.  Nothing is fabricated; if the critic cannot be
loaded the script exits and says so.

    python scripts/validate_counterfactual.py --episodes 2 --epochs 420,900,1380
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bhmtcrl.config import dump_json, load_config  # noqa: E402
from bhmtcrl.trainer import Trainer  # noqa: E402

MODES = ["11", "10", "01", "00"]


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="bh_mtcrl")
    ap.add_argument("--ckpt", default="results/raw/bh_mtcrl_v3/seed0/model_final.pt")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", default="420,900,1380")
    ap.add_argument("--end", type=int, default=1800)
    ap.add_argument("--out", default="results/statistics/counterfactual_validation.json")
    args = ap.parse_args()

    cfg = load_config("configs/default.yaml")
    cfg["sim"]["end"] = args.end
    cfg["sim"]["clearance"] = 0
    cfg["emission"]["mode"] = "edge"
    epochs = [int(x) for x in args.epochs.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    rows, pred_rows = [], []
    for seed in seeds:
        tr = Trainer(cfg, algo=args.algo, seed=seed, tag="_cfval")
        tr.load(str(ROOT / args.ckpt))
        if tr.joint_q is None:
            print("joint critic not available for this algo; abort")
            return
        for j in epochs:
            realised, preds, state_emb = {}, {}, None
            for mode in MODES:
                tr.branch = (j, mode)
                out = tr.run_episode(training=False, collect=False, deterministic=True)
                bo = out["branch"]
                realised[mode] = {"reward": bo["reward"], "co2": bo["co2"], "ttt": bo["ttt"],
                                  "n_steps": bo["n"]}
                if mode == "11":
                    state_emb = out["branch_emb"]
                    S = np.asarray(out["branch_state"], np.float32)
            if state_emb is None:
                continue
            combos = {"11": ("r_learn", "s_learn"), "10": ("r_learn", "s_ref"),
                      "01": ("r_ref", "s_learn"), "00": ("r_ref", "s_ref")}
            with torch.no_grad():
                for mode, (rk, sk) in combos.items():
                    preds[mode] = float(tr.joint_q.predict(S, state_emb[rk], state_emb[sk]))
            rw = {m: realised[m]["reward"] for m in MODES}
            rows.append({"seed": seed, "epoch_s": j,
                         **{f"Q_{m}": preds[m] for m in MODES},
                         **{f"R_{m}": rw[m] for m in MODES},
                         **{f"co2_{m}": realised[m]["co2"] for m in MODES},
                         **{f"ttt_{m}": realised[m]["ttt"] for m in MODES}})
            pred_rows.append(([preds[m] for m in MODES], [rw[m] for m in MODES]))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        tr.env.close()

    if not rows:
        print("no counterfactual sample collected")
        return
    q = np.array([r[0] for r in pred_rows])
    r_ = np.array([r[1] for r in pred_rows])
    err = q - r_
    # centre each state's prediction/return block: the critic is identified up to
    # a state-dependent constant, and the credit assignment only uses differences
    qc = q - q.mean(axis=1, keepdims=True)
    rc = r_ - r_.mean(axis=1, keepdims=True)
    inter_q = q[:, 0] - q[:, 1] - q[:, 2] + q[:, 3]
    inter_r = r_[:, 0] - r_[:, 1] - r_[:, 2] + r_[:, 3]
    summary = {
        "n_states": int(len(rows)),
        "n_branches": int(len(rows) * 4),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae_centred": float(np.abs(qc - rc).mean()),
        "rmse_centred": float(np.sqrt(((qc - rc) ** 2).mean())),
        "spearman_mean": float(np.nanmean([spearman(a, b) for a, b in pred_rows])),
        "interaction_sign_agreement": float(np.mean(np.sign(inter_q) == np.sign(inter_r))),
        "inter_q": inter_q.tolist(), "inter_r": inter_r.tolist(),
        "return_scale": float(np.abs(r_).mean()),
        "note": ("Returns are undiscounted sums from the branch epoch to the end of the "
                 "episode; Q is the critic output at the branch state. Centred metrics "
                 "remove a state-level constant that credit assignment is invariant to."),
    }
    dump_json(rows, str(ROOT / args.out))
    dump_json(summary, str(ROOT / args.out.replace(".json", "_summary.json")))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
