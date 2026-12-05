"""Independent two-worker startup collection and frozen interval prediction."""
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
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_startup/predictive_v1"
SEEDS = (651, 652, 653, 661, 662, 663)


def child(seed: int) -> None:
    from utils.behavior.startup_prediction_collector import StartupPredictionCollector
    import utils.behavior.service_landmarks as module
    import scripts.run_dbh_safety_s4 as safety
    module.ServiceLandmarkCollector = StartupPredictionCollector
    base.OUT = OUT
    # The shared evaluation wrapper expects this diagnostics-only counter.
    original = StartupPredictionCollector.__init__
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.risk_counts = self.startup_counts
    StartupPredictionCollector.__init__ = initialize
    base.child(seed)
    safety.target_output = lambda ignored: base.target(seed)
    report = safety.analyze(321, (OUT / str(seed) / "evaluation.log").read_text())
    report.update(seed=seed, simulation_seed=seed, checkpoint_seed=321)
    base.save(OUT / str(seed) / "safety.json", report)


def fit() -> dict:
    import numpy as np
    import torch
    from utils.behavior.startup_likelihood import interval_nll
    torch.set_num_threads(2)
    datasets, changes, sample_counts = {}, {}, {}
    for seed in SEEDS:
        directory = OUT / str(seed)
        with (directory / "crossings.jsonl").open() as stream:
            crossings = {(r["vehicle"], r["incoming_lane"], r["interval_end"]) for r in map(json.loads, stream)}
        records = [json.loads(line) for line in (directory / "startup_events.jsonl").read_text().splitlines()]
        rows = []
        for r in records:
            assert r["pre_onset_feature_time"] <= r["green_onset_interval"][0]
            if r["event"]:
                assert (r["vehicle"], r["incoming_lane"], r["observation_end"]) in crossings
            if r["empty_at_onset"]:
                assert not r["event"] and r["latency_interval"] is None
            exposure = max(0., r["observation_end"] - r["green_onset_interval"][1])
            if r["initially_queued"] and not r["empty_at_onset"] and (r["event"] or exposure > 0):
                rows.append(r)
        assert sum(r["event"] for r in rows) >= 100
        sample_counts[str(seed)] = {"raw": len(records), "fitted": len(rows), "events": sum(r["event"] for r in rows)}
        xs, histories, types, lower, upper, events = [], [], [], [], [], []
        for r in rows:
            f = r["pre_onset_features"]
            xs.append([f[k] for k in ("distance", "speed", "lane_count", "queue", "acceleration", "history_samples", "history_span")]
                      + [1.] + [float(r["executed_action_id"] == a) for a in range(4)])
            histories.append([f["history_accel_mean"], f["history_accel_std"], f["history_deceleration_fraction"]])
            types.append([float(f["oracle_type"] == t) for t in ("behavior_calm", "behavior_neutral", "behavior_aggressive")])
            lo, hi = r["latency_interval"] if r["event"] else (max(0., r["observation_end"] - r["green_onset_interval"][1]), 0.)
            lower.append(lo); upper.append(hi); events.append(r["event"])
        x, types, histories = (np.asarray(v, dtype=np.float32) for v in (xs, types, histories))
        shuffled = types.copy()
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[(r["incoming_lane"], int(r["green_onset_interval"][0] // 300))].append(i)
        rng = np.random.RandomState(771)
        for indices in groups.values():
            shuffled[indices] = types[rng.permutation(indices)]
        changes[str(seed)] = float(np.any(types != shuffled, axis=1).mean())
        datasets[seed] = {"traffic": np.column_stack((x, types * 0)), "oracle": np.column_stack((x, types)),
            "shuffled": np.column_stack((x, shuffled)), "history": np.column_stack((x, histories)),
            "lo": np.array(lower), "hi": np.array(upper), "event": np.array(events, dtype=bool)}
    scores, scalers = [], {}
    for variant in ("traffic", "oracle", "shuffled", "history"):
        train = np.concatenate([datasets[s][variant] for s in SEEDS[:3]])
        mean, std = train.mean(0), train.std(0)
        std[std < 1e-6] = 1.
        scalers[variant] = {"mean": mean.tolist(), "std": std.tolist()}
        x = torch.tensor((train - mean) / std)
        lo, hi, e = [torch.tensor(np.concatenate([datasets[s][k] for s in SEEDS[:3]])) for k in ("lo", "hi", "event")]
        for model_seed in (761, 762, 763):
            torch.manual_seed(model_seed)
            model = torch.nn.Sequential(torch.nn.Linear(15, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2))
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            rng = torch.Generator().manual_seed(model_seed)
            for epoch in range(20):
                for indices in torch.randperm(len(x), generator=rng).split(256):
                    opt.zero_grad()
                    loss = interval_nll(model(x[indices]), lo[indices], hi[indices], e[indices])
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite training loss")
                    loss.backward(); opt.step()
            torch.save(model.state_dict(), OUT / f"{variant}_{model_seed}.pt")
            with torch.no_grad():
                for seed in SEEDS[3:]:
                    d = datasets[seed]
                    loss = interval_nll(model(torch.tensor((d[variant] - mean) / std)),
                                        torch.tensor(d["lo"]), torch.tensor(d["hi"]), torch.tensor(d["event"]))
                    scores.append({"variant": variant, "model_seed": model_seed, "simulation_seed": seed, "nll": float(loss)})
            base.save(OUT / "fit_progress.json", {"completed": len(scores) // 3, "total": 12})
    comparisons = []
    for method, control in (("oracle", "traffic"), ("oracle", "shuffled"), ("history", "traffic")):
        gains = []
        for seed in SEEDS[3:]:
            means = {v: float(np.mean([r["nll"] for r in scores if r["variant"] == v and r["simulation_seed"] == seed])) for v in (method, control)}
            if means[control] <= 0:
                raise ValueError("INCONCLUSIVE_SCALE")
            gains.append(100 * (means[control] - means[method]) / means[control])
        comparisons.append({"method": method, "baseline": control, "seed_gains_percent": gains,
            "mean_gain_percent": float(np.mean(gains)), "pass": bool(np.mean(gains) >= 1 and sum(g > 0 for g in gains) >= 2 and min(gains) >= -5)})
    safe = all(json.loads((OUT / str(s) / "safety.json").read_text())["gate_pass"] for s in SEEDS)
    eligible = safe and min(changes.values()) >= .1
    base.save(OUT / "scalers.json", scalers)
    return {"scores": scores, "comparisons": comparisons, "samples": sample_counts, "shuffle_fraction": changes,
        "physical_safety_all_pass": safe, "label_audit": "PASS", "oracle_gate_pass": eligible and all(r["pass"] for r in comparisons[:2]),
        "history_gate_pass": eligible and comparisons[2]["pass"], "policy_training_authorized": False, "control_gain": "UNTESTED"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child); return
    import scripts.run_dbh_safety_s4 as safety
    if OUT.exists():
        raise FileExistsError("Existing batch preserved")
    ref = json.loads((ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg").read_text())
    manifest = safety.checkpoint_manifest(321)
    paths = [Path(__file__), ROOT / "scripts/run_h20_predictive_gate.py", ROOT / "world/world_sumo.py",
        ROOT / "experiments/h20-service-dynamics/protocol_startup_prediction_v1.md"]
    paths += [ROOT / "utils/behavior" / f for f in ("startup_likelihood.py", "startup_events.py", "startup_collector.py", "startup_prediction_collector.py", "service_events.py")]
    paths += [ROOT / ref["dir"] / ref[k] for k in ("roadnetFile", "flowFile")]
    hashes = {str(p.relative_to(ROOT)): base.digest(p) for p in paths}
    for seed in SEEDS:
        if base.target(seed).exists() or (ROOT / f"configs/sim/changsha4x4_h20_seed{seed}.cfg").exists():
            raise FileExistsError(f"seed{seed} already staged")
    OUT.mkdir(parents=True)
    base.save(OUT / "registration.json", {"hashes": hashes, "train_seeds": list(SEEDS[:3]), "test_seeds": list(SEEDS[3:]), "max_parallel": 2, "checkpoint_manifest": manifest})
    for seed in SEEDS:
        directory = OUT / str(seed); directory.mkdir()
        xml = ET.Element("configuration"); inp = ET.SubElement(xml, "input")
        for key, tag in (("roadnetFile", "net-file"), ("flowFile", "route-files")):
            ET.SubElement(inp, tag, value=str((ROOT / ref["dir"] / ref[key]).resolve()))
        ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value=str(seed))
        ET.SubElement(ET.SubElement(xml, "time"), "step-length", value="0.5")
        ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1")
        runtime = directory / "runtime.sumocfg"; ET.ElementTree(xml).write(runtime)
        base.save(ROOT / f"configs/sim/changsha4x4_h20_seed{seed}.cfg", {**ref, "seed": seed, "name": f"changsha4x4_h20_seed{seed}", "combined_file": str(runtime.resolve())})
        (base.target(seed) / "model").mkdir(parents=True)
        for name in manifest:
            shutil.copy2(safety.source_model_dir(321) / name, base.target(seed) / "model" / name)
    def collect(seed):
        env = os.environ.copy(); env["SUMO_HOME"] = "/usr/share/sumo"
        with (OUT / str(seed) / "evaluation.log").open("x") as log:
            p = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child", str(seed)], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if p.returncode:
            raise RuntimeError(f"seed{seed} returncode{p.returncode}")
        return seed
    try:
        base.save(OUT / "status.json", {"status": "COLLECTING", "completed": 0, "total": 6})
        with ThreadPoolExecutor(max_workers=2) as pool:
            completed = []
            for future in as_completed([pool.submit(collect, s) for s in SEEDS]):
                completed.append(future.result())
                base.save(OUT / "status.json", {"status": "COLLECTING", "completed": len(completed), "seeds": completed, "total": 6})
                print(f"collected {len(completed)}/6", flush=True)
        base.save(OUT / "status.json", {"status": "FITTING", "completed": 6, "total": 6})
        result = fit()
        result["hashes_unchanged"] = all(base.digest(ROOT / p) == h for p, h in hashes.items())
        if not result["hashes_unchanged"]:
            raise ValueError("frozen inputs changed")
        base.save(OUT / "decision.json", result)
        base.save(OUT / "status.json", {"status": "COMPLETED", "completed": 6, "total": 6})
        print(json.dumps(result["comparisons"], indent=2))
    except Exception as error:
        base.save(OUT / "failure.json", {"error": repr(error)})
        base.save(OUT / "status.json", {"status": "FAILED", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
