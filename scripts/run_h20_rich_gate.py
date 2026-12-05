"""Two-process H20 richer-control collection and frozen predictive comparison."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_predictive_gate as base

OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_predictive/rich_v2"
SEEDS = (621, 622, 623, 631, 632, 633)


def child(seed: int) -> None:
    import utils.behavior.service_landmarks as module
    from utils.behavior.rich_service_landmarks import RichServiceLandmarkCollector
    import scripts.run_dbh_safety_s4 as safety
    module.ServiceLandmarkCollector = RichServiceLandmarkCollector
    base.OUT = OUT
    base.child(seed)
    safety.target_output = lambda ignored: base.target(seed)
    report = safety.analyze(321, (OUT / str(seed) / "evaluation.log").read_text())
    report.update(seed=seed, simulation_seed=seed, frozen_checkpoint_seed=321)
    base.save(OUT / str(seed) / "safety.json", report)


def fit() -> dict:
    import numpy as np
    import torch
    torch.set_num_threads(2)
    data = {}
    perturb = {}
    for seed in SEEDS:
        rows = [json.loads(line) for line in (OUT / str(seed) / "service_risk_sets.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["at_risk_steps"] > 0]
        events = np.array([r["event"] for r in rows], dtype=bool)
        if events.sum() < 100:
            raise ValueError(f"insufficient events seed{seed}")
        x = np.array([r["rich_features"] + [r["history_span"]] for r in rows], dtype=np.float32)
        history = np.array([r["history_features"] for r in rows], dtype=np.float32)
        types = np.array([[float(r["type_oracle"] == t) for t in
                         ("behavior_calm", "behavior_neutral", "behavior_aggressive")] for r in rows], dtype=np.float32)
        shuffled = types.copy()
        groups = defaultdict(list)
        for index, row in enumerate(rows):
            groups[(row["incoming_lane"], int(row["start"] // 300))].append(index)
        rng = np.random.RandomState(751)
        for indices in groups.values():
            shuffled[indices] = types[rng.permutation(indices)]
        perturb[str(seed)] = float(np.any(types != shuffled, axis=1).mean())
        data[seed] = {"traffic": np.column_stack((x, types * 0)), "oracle": np.column_stack((x, types)),
                      "shuffled": np.column_stack((x, shuffled)), "history": np.column_stack((x, history)),
                      "n": np.array([r["at_risk_steps"] for r in rows]), "e": events}
    scores = []
    scalers = {}
    for variant in ("traffic", "oracle", "shuffled", "history"):
        training = np.concatenate([data[s][variant] for s in SEEDS[:3]])
        mean, std = training.mean(0), training.std(0)
        std[std < 1e-6] = 1
        scalers[variant] = {"mean": mean.tolist(), "std": std.tolist()}
        train_x = torch.tensor((training - mean) / std)
        train_n = torch.tensor(np.concatenate([data[s]["n"] for s in SEEDS[:3]]))
        train_e = torch.tensor(np.concatenate([data[s]["e"] for s in SEEDS[:3]]))
        for model_seed in (721, 722, 723):
            torch.manual_seed(model_seed)
            model = torch.nn.Sequential(torch.nn.Linear(14, 32), torch.nn.Tanh(), torch.nn.Linear(32, 20))
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            rng = torch.Generator().manual_seed(model_seed)
            for epoch in range(20):
                for indices in torch.randperm(len(train_x), generator=rng).split(256):
                    optimizer.zero_grad()
                    loss = base.hazard_nll(model(train_x[indices]), train_n[indices], train_e[indices])
                    loss.backward()
                    optimizer.step()
            torch.save(model.state_dict(), OUT / f"{variant}_{model_seed}.pt")
            with torch.no_grad():
                for seed in SEEDS[3:]:
                    value = base.hazard_nll(model(torch.tensor((data[seed][variant] - mean) / std)),
                                            torch.tensor(data[seed]["n"]), torch.tensor(data[seed]["e"]))
                    scores.append({"variant": variant, "model_seed": model_seed, "simulation_seed": seed, "nll": float(value)})
            base.save(OUT / "fit_progress.json", {"fits_completed": len(scores) // 3, "total": 12})
    base.save(OUT / "training_scalers.json", scalers)
    comparisons = []
    for method, control in (("oracle", "traffic"), ("oracle", "shuffled"), ("history", "traffic")):
        gains = []
        for seed in SEEDS[3:]:
            means = {v: np.mean([r["nll"] for r in scores if r["variant"] == v and r["simulation_seed"] == seed]) for v in (method, control)}
            gains.append(float(100 * (means[control] - means[method]) / means[control]))
        comparisons.append({"method": method, "baseline": control, "seed_gains_percent": gains,
            "mean_gain_percent": float(np.mean(gains)), "positive_seed_count": sum(g > 0 for g in gains),
            "pass": bool(np.mean(gains) >= 1 and sum(g > 0 for g in gains) >= 2 and min(gains) >= -5)})
    safe = all(json.loads((OUT / str(s) / "safety.json").read_text())["gate_pass"] for s in SEEDS)
    eligible = safe and min(perturb.values()) >= .1
    return {"scores": scores, "comparisons": comparisons, "physical_safety_all_pass": safe,
            "shuffle_changed_fraction": perturb, "oracle_gate_pass": eligible and all(c["pass"] for c in comparisons[:2]),
            "history_gate_pass": eligible and comparisons[2]["pass"], "control_effectiveness": "UNTESTED",
            "long_training_authorized": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    import scripts.run_dbh_safety_s4 as safety
    if OUT.exists():
        raise FileExistsError("Existing rich gate preserved; no duplicate run")
    reference = json.loads((ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg").read_text())
    manifest = safety.checkpoint_manifest(321)
    files = [Path(__file__), ROOT / "scripts/run_h20_predictive_gate.py",
             ROOT / "utils/behavior/rich_service_landmarks.py", ROOT / "utils/behavior/service_landmarks.py",
             ROOT / "utils/behavior/service_events.py", ROOT / "experiments/h20-service-dynamics/protocol_predictive_rich_v2.md",
             ROOT / "world/world_sumo.py", ROOT / "agent/ppo.py",
             ROOT / reference["dir"] / reference["flowFile"], ROOT / reference["dir"] / reference["roadnetFile"]]
    hashes = {str(p.relative_to(ROOT)): base.digest(p) for p in files}
    for seed in SEEDS:
        if base.target(seed).exists() or (ROOT / f"configs/sim/changsha4x4_h20_seed{seed}.cfg").exists():
            raise FileExistsError(f"seed {seed} output/config already exists")
    OUT.mkdir(parents=True)
    base.save(OUT / "registration.json", {"hashes": hashes, "train_seeds": list(SEEDS[:3]),
        "heldout_seeds": list(SEEDS[3:]), "max_parallel": 2, "checkpoint_manifest": manifest,
        "note": "evaluation prefixes inherit the v1 launcher name; seeds and outputs are distinct"})
    for seed in SEEDS:
        directory = OUT / str(seed)
        directory.mkdir()
        xml = ET.Element("configuration")
        inputs = ET.SubElement(xml, "input")
        ET.SubElement(inputs, "net-file", value=str((ROOT / reference["dir"] / reference["roadnetFile"]).resolve()))
        ET.SubElement(inputs, "route-files", value=str((ROOT / reference["dir"] / reference["flowFile"]).resolve()))
        ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value=str(seed))
        ET.SubElement(ET.SubElement(xml, "time"), "step-length", value="0.5")
        ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1")
        runtime = directory / "runtime.sumocfg"
        ET.ElementTree(xml).write(runtime)
        base.save(ROOT / f"configs/sim/changsha4x4_h20_seed{seed}.cfg", {**reference,
            "seed": seed, "name": f"changsha4x4_h20_seed{seed}", "combined_file": str(runtime.resolve())})
        (base.target(seed) / "model").mkdir(parents=True)
        for name in manifest:
            shutil.copy2(safety.source_model_dir(321) / name, base.target(seed) / "model" / name)

    def collect(seed):
        env = os.environ.copy()
        env["SUMO_HOME"] = "/usr/share/sumo"
        with (OUT / str(seed) / "evaluation.log").open("x") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child", str(seed)], env=env,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode:
            raise RuntimeError(f"collection failed seed{seed}, returncode{result.returncode}")
        return seed

    try:
        base.save(OUT / "status.json", {"status": "COLLECTING", "completed": 0, "total": 6, "max_parallel": 2})
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(collect, seed) for seed in SEEDS]
            completed = []
            for future in as_completed(futures):
                seed = future.result()
                completed.append(seed)
                base.save(OUT / "status.json", {"status": "COLLECTING", "completed": len(completed),
                    "completed_seeds": completed, "total": 6, "max_parallel": 2})
                print(json.dumps({"completed_seed": seed, "completed": len(completed)}), flush=True)
        base.save(OUT / "status.json", {"status": "FITTING", "completed": 6, "total": 6})
        decision = fit()
        decision["frozen_inputs_unchanged"] = all(base.digest(ROOT / p) == h for p, h in hashes.items())
        if not decision["frozen_inputs_unchanged"]:
            decision.update(oracle_gate_pass=False, history_gate_pass=False)
        base.save(OUT / "decision.json", decision)
        base.save(OUT / "status.json", {"status": "COMPLETED", "completed": 6, "total": 6,
            "oracle_gate_pass": decision["oracle_gate_pass"], "history_gate_pass": decision["history_gate_pass"]})
        print(json.dumps(decision, indent=2))
    except Exception as error:
        base.save(OUT / "failure.json", {"status": "FAILED_OR_INCONCLUSIVE", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
