"""Frozen-policy common trajectories and censored H20 oracle prediction gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_predictive/v1"
SEEDS = (601, 602, 603, 611, 612, 613)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def target(seed: int) -> Path:
    return ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc" / f"changsha4x4_h20_seed{seed}" / f"h20_predictive_v1_seed{seed}"


def hazard_nll(logits, n, e):
    import torch
    bins = torch.arange(logits.shape[1], device=logits.device)[None, :]
    observed = bins < n[:, None]
    labels = e[:, None] & (bins == n[:, None] - 1)
    return (torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none") * observed).sum(1).mean()


def child(seed: int) -> None:
    from world.world_sumo import World
    from utils.behavior.service_landmarks import ServiceLandmarkCollector
    original = World.step
    collectors = []

    def measured(world, *args, **kwargs):
        if not collectors:
            if int(world.eng.simulation.getOption("seed")) != seed:
                raise ValueError("SUMO seed mismatch")
            collectors.append(ServiceLandmarkCollector(world, OUT / str(seed)))
        collectors[0].before_step()
        value = original(world, *args, **kwargs)
        collectors[0].after_step()
        return value

    World.step = measured
    sys.argv = ["run.py", "-t", "tsc", "-a", "safety_s4_shared_ppo_lc", "-w", "sumo",
                "-n", f"changsha4x4_h20_seed{seed}", "-d", "onfly", "--interface", "libsumo",
                "--seed", str(seed), "--prefix", f"h20_predictive_v1_seed{seed}", "--ngpu", "0", "--debug", "false"]
    try:
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    finally:
        for collector in collectors:
            collector.close()
            save(OUT / str(seed) / "counts.json", {"steps": collector.steps,
                "crossings": collector.counts, "risk_sets": collector.risk_counts})


def fit() -> dict:
    import numpy as np
    import torch
    torch.set_num_threads(2)
    data = {}
    perturbations = {}
    for seed in SEEDS:
        rows = [json.loads(line) for line in (OUT / str(seed) / "service_risk_sets.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["at_risk_steps"] > 0]
        types = ["behavior_calm", "behavior_neutral", "behavior_aggressive"]
        x = np.array([[r["distance_before"], r["speed_before"], r["lane_count_before"], r["queue_before"],
                      *[int(r["type_oracle"] == name) for name in types]] for r in rows], dtype=np.float32)
        durations = np.array([r["at_risk_steps"] for r in rows])
        events = np.array([r["event"] for r in rows], dtype=bool)
        if not len(rows) or events.sum() < 100 or durations.max() > 20:
            raise ValueError(f"insufficient/invalid risk sets for seed {seed}")
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[(row["incoming_lane"], int(row["start"] // 300))].append(i)
        shuffled = x.copy()
        rng = np.random.RandomState(731)
        for indices in groups.values():
            shuffled[indices, 4:] = x[rng.permutation(indices), 4:]
        perturbations[str(seed)] = float(np.any(x[:, 4:] != shuffled[:, 4:], axis=1).mean())
        data[seed] = (x, shuffled, durations, events)
    train = np.concatenate([data[s][0] for s in SEEDS[:3]])
    mean, std = train[:, :4].mean(0), train[:, :4].std(0)
    std[std < 1e-6] = 1.0

    def tensors(seeds, variant):
        xs, ns, es = [], [], []
        for seed in seeds:
            x, shuffled, n, e = data[seed]
            x = (shuffled if variant == "shuffled" else x).copy()
            x[:, :4] = (x[:, :4] - mean) / std
            if variant == "traffic":
                x[:, 4:] = 0
            xs.append(x)
            ns.append(n)
            es.append(e)
        return (torch.tensor(np.concatenate(xs)), torch.tensor(np.concatenate(ns)), torch.tensor(np.concatenate(es)))

    def loss(model, x, n, e):
        return hazard_nll(model(x), n, e)

    scores = []
    for model_seed in (701, 702, 703):
        for variant in ("traffic", "oracle", "shuffled"):
            torch.manual_seed(model_seed)
            model = torch.nn.Sequential(torch.nn.Linear(7, 32), torch.nn.Tanh(), torch.nn.Linear(32, 20))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            x, n, e = tensors(SEEDS[:3], variant)
            generator = torch.Generator().manual_seed(model_seed)
            for epoch in range(20):
                for batch in torch.randperm(len(x), generator=generator).split(256):
                    optimizer.zero_grad()
                    value = loss(model, x[batch], n[batch], e[batch])
                    value.backward()
                    optimizer.step()
            torch.save(model.state_dict(), OUT / f"{variant}_{model_seed}.pt")
            with torch.no_grad():
                for seed in SEEDS[3:]:
                    score = float(loss(model, *tensors((seed,), variant)))
                    scores.append({"model_seed": model_seed, "simulation_seed": seed, "variant": variant, "nll": score})
            save(OUT / "fit_progress.json", {"completed_fit": len(scores) // 3, "total_fit": 9})
    comparisons = []
    for baseline in ("traffic", "shuffled"):
        gains = []
        for seed in SEEDS[3:]:
            averages = {v: float(np.mean([r["nll"] for r in scores if r["simulation_seed"] == seed and r["variant"] == v])) for v in (baseline, "oracle")}
            gains.append(100 * (averages[baseline] - averages["oracle"]) / averages[baseline])
        comparisons.append({"baseline": baseline, "seed_gains_percent": gains,
            "mean_gain_percent": float(np.mean(gains)), "positive_seed_count": sum(g > 0 for g in gains),
            "pass": bool(np.mean(gains) >= 1 and sum(g > 0 for g in gains) >= 2 and min(gains) >= -5)})
    safe = all(json.loads((OUT / str(s) / "safety.json").read_text())["gate_pass"] for s in SEEDS)
    passed = safe and min(perturbations.values()) >= .1 and all(c["pass"] for c in comparisons)
    return {"status": "PASS" if passed else "FAIL", "scores": scores, "comparisons": comparisons,
        "shuffle_changed_fraction": perturbations, "physical_safety_all_pass": safe,
        "control_effectiveness": "UNTESTED", "long_training_authorized": False,
        "scope": "oracle residual green-service prediction only"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if args.child:
        child(args.child)
        return
    import scripts.run_dbh_safety_s4 as safety
    if OUT.exists():
        raise FileExistsError("Existing predictive gate preserved; do not duplicate")
    if not json.loads((ROOT / "outputs/behavior_signal_summary/dbh_h20_measurement/v1/decision.json").read_text())["measurement_pass"]:
        raise ValueError("Measurement pilot failed")
    manifest = safety.checkpoint_manifest(321)
    reference = json.loads((ROOT / "configs/sim/changsha4x4_safety_s4_seed321.cfg").read_text())
    files = [Path(__file__), ROOT / "utils/behavior/service_landmarks.py", ROOT / "utils/behavior/service_events.py",
             ROOT / "experiments/h20-service-dynamics/protocol_predictive_v1.md", ROOT / "world/world_sumo.py",
             ROOT / "agent/ppo.py", ROOT / reference["dir"] / reference["flowFile"], ROOT / reference["dir"] / reference["roadnetFile"]]
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in files}
    for seed in SEEDS:
        if target(seed).exists() or (ROOT / f"configs/sim/changsha4x4_h20_seed{seed}.cfg").exists():
            raise FileExistsError(f"seed {seed} output/config exists")
    OUT.mkdir(parents=True)
    save(OUT / "registration.json", {"hashes": frozen, "checkpoint_seed": 321, "checkpoints": manifest,
                                      "train_seeds": list(SEEDS[:3]), "heldout_seeds": list(SEEDS[3:])})
    try:
        for index, seed in enumerate(SEEDS):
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
            config = {**reference, "seed": seed, "name": f"changsha4x4_h20_seed{seed}", "combined_file": str(runtime.resolve())}
            save(ROOT / f"configs/sim/changsha4x4_h20_seed{seed}.cfg", config)
            (target(seed) / "model").mkdir(parents=True)
            for name in manifest:
                shutil.copy2(safety.source_model_dir(321) / name, target(seed) / "model" / name)
            save(OUT / "status.json", {"status": "COLLECTING", "completed": index, "total": 6, "running_seed": seed})
            env = os.environ.copy()
            env["SUMO_HOME"] = "/usr/share/sumo"
            with (directory / "evaluation.log").open("x") as log:
                result = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child", str(seed)], env=env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            if result.returncode:
                raise RuntimeError(f"seed {seed} failed, returncode {result.returncode}")
            safety.target_output = lambda ignored: target(seed)
            audited = safety.analyze(321, (directory / "evaluation.log").read_text())
            audited["simulation_seed"] = seed
            audited["seed"] = seed
            audited["frozen_checkpoint_seed"] = 321
            save(directory / "safety.json", audited)
            print(json.dumps({"collected_seed": seed, "physical_gate": audited["gate_pass"]}), flush=True)
        save(OUT / "status.json", {"status": "FITTING", "completed": 6, "total": 6})
        decision = fit()
        decision["frozen_inputs_unchanged"] = all(digest(ROOT / p) == h for p, h in frozen.items())
        if not decision["frozen_inputs_unchanged"]:
            decision["status"] = "FAIL_INPUT_MUTATION"
        save(OUT / "decision.json", decision)
        save(OUT / "status.json", {"status": "COMPLETED", "decision": decision["status"], "total": 6, "completed": 6})
        print(json.dumps(decision, indent=2))
    except Exception as error:
        save(OUT / "failure.json", {"status": "FAILED_OR_INCONCLUSIVE", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
