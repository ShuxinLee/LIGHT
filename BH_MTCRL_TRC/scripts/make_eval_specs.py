"""Generate the evaluation specification files from one place.

Every spec shares the same evaluation horizon, the same test seeds and the same
demand realisation per seed, so that all methods see an identical vehicle fleet
and comparisons stay paired.

    python scripts/make_eval_specs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TAG = "_v3"
EP = 20
SEEDS = [0, 1, 2, 3, 4]


def ckpt(algo: str, seed: int) -> str:
    return f"results/raw/{algo}{TAG}/seed{seed}/model_final.pt"


def main() -> None:
    base = {"config": "configs/default.yaml", "tag": TAG, "end": 3600,
            "clearance": 1200, "mode": "edge", "dump_edges": True}

    main_methods = [
        {"label": "FixedTime", "algo": "fixed_time"},
        {"label": "MaxPressure", "algo": "max_pressure"},
        {"label": "MP_EcoRoute", "algo": "mp_ecoroute"},
    ]
    for s in (0, 1):
        main_methods.append({"label": f"Independent_s{s}", "algo": "independent",
                             "train_seed": s, "ckpt": ckpt("independent", s)})
        main_methods.append({"label": f"SharedReward_s{s}", "algo": "shared_reward",
                             "train_seed": s, "ckpt": ckpt("shared_reward", s)})
    for s in (0, 1, 2):
        main_methods.append({"label": f"MTNB_s{s}", "algo": "mt_no_behavior",
                             "train_seed": s, "ckpt": ckpt("mt_no_behavior", s)})
        main_methods.append({"label": f"BH_s{s}", "algo": "bh_mtcrl",
                             "train_seed": s, "ckpt": ckpt("bh_mtcrl", s)})
    abl = [("A1_NoBehavior", "no_behavior"), ("A2_NoDynSat", "no_dynsat"),
           ("A3_NoFeedback", "no_feedback"), ("A4_NoMultiScale", "no_multiscale"),
           ("A5_NoCounterfactual", "no_counterfactual"), ("A6_NoCarbon", "no_carbon"),
           ("A7_OneWayR2S", "oneway_r2s"), ("A8_OneWayS2R", "oneway_s2r")]
    for label, algo in abl:
        main_methods.append({"label": label, "algo": algo, "train_seed": 0,
                             "ckpt": ckpt(algo, 0)})

    specs = {
        "eval_main.json": dict(base, test_seeds=SEEDS, out_dir="results/eval/main",
                               methods=main_methods),
    }

    # ---- 2x2 decomposition (frozen joint policy, module replacement) --------
    decomp = dict(base, test_seeds=[0, 1, 2], out_dir="results/eval/decomp", methods=[
        {"label": "E00_ref_ref", "algo": "fixed_time"},
        {"label": "E10_route_ref", "algo": "bh_mtcrl", "train_seed": 0,
         "ckpt": ckpt("bh_mtcrl", 0),
         "flags": {"signal_learning": False, "signal_baseline": "fixed"}},
        {"label": "E01_ref_signal", "algo": "bh_mtcrl", "train_seed": 0,
         "ckpt": ckpt("bh_mtcrl", 0),
         "flags": {"route_learning": False}},
        {"label": "E11_route_signal", "algo": "bh_mtcrl", "train_seed": 0,
         "ckpt": ckpt("bh_mtcrl", 0)},
    ])
    specs["eval_decomp.json"] = decomp

    # ---- AV penetration sweep ----------------------------------------------
    pen_methods = []
    for p in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        tagp = f"p{int(round(p * 100)):03d}"
        pen_methods.append({"label": f"BH_{tagp}", "algo": "bh_mtcrl", "train_seed": 0,
                            "ckpt": ckpt("bh_mtcrl", 0), "overrides": {"p_av": p}})
        pen_methods.append({"label": f"MPEco_{tagp}", "algo": "mp_ecoroute",
                            "overrides": {"p_av": p}})
        pen_methods.append({"label": f"Fixed_{tagp}", "algo": "fixed_time",
                            "overrides": {"p_av": p}})
    specs["eval_penetration.json"] = dict(base, test_seeds=[0, 1, 2],
                                          out_dir="results/eval/penetration",
                                          dump_edges=False, methods=pen_methods)

    # ---- aggressive share sweep (inside the human-driven fleet) ------------
    agg_methods = []
    for a in (0.1, 0.2, 0.3, 0.4, 0.5):
        taga = f"a{int(round(a * 100)):02d}"
        agg_methods.append({"label": f"BH_{taga}", "algo": "bh_mtcrl", "train_seed": 0,
                            "ckpt": ckpt("bh_mtcrl", 0), "overrides": {"agg": a}})
        agg_methods.append({"label": f"MPEco_{taga}", "algo": "mp_ecoroute",
                            "overrides": {"agg": a}})
        agg_methods.append({"label": f"Fixed_{taga}", "algo": "fixed_time",
                            "overrides": {"agg": a}})
    specs["eval_aggressive.json"] = dict(base, test_seeds=[0, 1, 2],
                                         out_dir="results/eval/aggressive",
                                         dump_edges=False, methods=agg_methods)

    # ---- demand sweep -------------------------------------------------------
    dem_methods = []
    for d in (0.6, 1.0, 1.4, 1.8):
        tagd = f"d{int(round(d * 100)):03d}"
        dem_methods.append({"label": f"BH_{tagd}", "algo": "bh_mtcrl", "train_seed": 0,
                            "ckpt": ckpt("bh_mtcrl", 0), "overrides": {"demand": d}})
        dem_methods.append({"label": f"MPEco_{tagd}", "algo": "mp_ecoroute",
                            "overrides": {"demand": d}})
        dem_methods.append({"label": f"Fixed_{tagd}", "algo": "fixed_time",
                            "overrides": {"demand": d}})
    specs["eval_demand.json"] = dict(base, test_seeds=[0, 1, 2],
                                     out_dir="results/eval/demand",
                                     dump_edges=False, methods=dem_methods)

    # ---- crossed p_av x aggressive-share design (single realisation per cell,
    #      used only for the response surface; the two axis sweeps above carry
    #      the three-seed quantitative claims) ------------------------------
    surf_methods = []
    for p in (0.0, 0.2, 0.3, 0.5, 0.7, 1.0):
        for a in (0.1, 0.3, 0.5):
            lab = f"p{int(round(p * 100)):03d}_a{int(round(a * 100)):02d}"
            surf_methods.append({"label": f"BH_{lab}", "algo": "bh_mtcrl", "train_seed": 0,
                                 "ckpt": ckpt("bh_mtcrl", 0),
                                 "overrides": {"p_av": p, "agg": a}})
            surf_methods.append({"label": f"MPEco_{lab}", "algo": "mp_ecoroute",
                                 "overrides": {"p_av": p, "agg": a}})
    specs["eval_surface.json"] = dict(base, test_seeds=[0],
                                      out_dir="results/eval/surface",
                                      dump_edges=False, methods=surf_methods)

    for name, spec in specs.items():
        path = ROOT / "configs" / name
        json.dump(spec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{name}: {len(spec['methods'])} methods x {len(spec['test_seeds'])} seeds "
              f"= {len(spec['methods']) * len(spec['test_seeds'])} episodes")


if __name__ == "__main__":
    main()
