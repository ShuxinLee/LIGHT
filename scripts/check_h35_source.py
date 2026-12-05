"""Freeze H35 source-only boundary before fixture execution; no traffic."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_h33_live_gate import digest, save_new


def check() -> None:
    cfg = json.loads((ROOT / "experiments/h35-individual-arrival-release/settings_v1.json").read_text())
    prior = json.loads((ROOT / cfg["prior_registration"]).read_text())
    protected = {key:prior[key] for key in ("hashes","protected_hashes","library_hashes","runtime_hashes")}
    for group in protected.values():
        for name,sha in group.items():
            path = Path(name) if name.startswith("/") else ROOT / name
            if digest(path) != sha:
                raise RuntimeError("old frozen input changed:" + name)
    output = ROOT / cfg["output_root"] / "source_v1"
    output.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__),ROOT/cfg["protocol"],ROOT/cfg["design"],ROOT/"experiments/h35-individual-arrival-release/settings_v1.json",
        ROOT/"utils/traffic/individual_arrival_release.py",ROOT/"utils/traffic/individual_prediction_models.py",
        ROOT/"tests/test_individual_arrival_release.py",ROOT/"scripts/review_h35_source.py"]
    modules = [importlib.import_module(name) for name in ("numpy","sklearn","sklearn.ensemble._hist_gradient_boosting.gradient_boosting")]
    reg = {"registered_utc":datetime.now(timezone.utc).isoformat(),"source_hashes":{str(p.relative_to(ROOT)):digest(p) for p in files},
        "library_hashes":{m.__file__:digest(Path(m.__file__)) for m in modules},"protected_groups":protected,"traffic_ticks":0}
    save_new(output/"registration.json",reg)
    env = dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    commands = [[sys.executable,"-m","unittest","tests.test_individual_arrival_release","-v"],
        [sys.executable,"scripts/review_h35_source.py",str(output)]]
    codes = []
    for index,command in enumerate(commands):
        run = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=cfg["source_timeout_seconds"])
        (output/f"source_{index}.log").write_text(run.stdout+run.stderr)
        codes.append(run.returncode)
        if run.returncode:
            break
    for group in [reg["source_hashes"],reg["library_hashes"],*protected.values()]:
        for name,sha in group.items():
            path = Path(name) if name.startswith("/") else ROOT/name
            if digest(path) != sha:
                raise RuntimeError("frozen source changed during test:"+name)
    report = {"status":"SOURCE_PASS" if codes==[0,0] else "SOURCE_FAIL","codes":codes,
        "finished_utc":datetime.now(timezone.utc).isoformat(),"traffic_ticks":0,"rl_updates":0}
    save_new(output/"source_result.json",report)
    print(json.dumps(report))
    if codes != [0,0]:
        raise SystemExit(1)


if __name__ == "__main__":
    check()
