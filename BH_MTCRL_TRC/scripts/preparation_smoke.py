"""Bounded preparation checks. Outputs isolated from historical experiments."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def main():
    from bhmtcrl.config import load_config
    from bhmtcrl.trainer import Trainer
    rows = []
    def check(name, fn):
        started = time.time()
        try:
            details = fn()
            rows.append(dict(check=name, status="PASS", wall_s=round(time.time()-started, 2), details=details))
        except Exception:
            rows.append(dict(check=name, status="FAIL", wall_s=round(time.time()-started, 2), error=traceback.format_exc()))
        print(json.dumps(rows[-1], default=str), flush=True)
    def config():
        cfg = load_config(str(ROOT / "configs/default.yaml"))
        cfg["sim"].update(end=300, clearance=0)
        return cfg
    def run(algo, training=False):
        tr = Trainer(config(), algo=algo, seed=987, out_dir=str(ROOT / "results/preparation_smoke" / algo))
        try:
            if training:
                tr.train(1, save_every=0)
                return {"episode": tr.episode, "history": tr.history}
            return tr.evaluate(1)
        finally:
            tr.env.close()
    def inspect_runtime():
        tr = Trainer(config(), algo="fixed_time", seed=987, out_dir=str(ROOT / "results/preparation_smoke/runtime"))
        try:
            tr.env.reset()
            for _ in range(100):
                tr.env.conn.simulationStep()
                active = tr.env.conn.vehicle.getIDList()
                av = [v for v in active if tr.env.conn.vehicle.getTypeID(v) == "behavior_av"]
                if av:
                    v = av[0]
                    old = list(tr.env.conn.vehicle.getRoute(v))
                    road = tr.env.conn.vehicle.getRoadID(v)
                    if road.startswith(":"):
                        continue
                    old = old[old.index(road):] if road in old else old
                    tr.env.conn.vehicle.setRoute(v, old)
                    co2 = float(tr.env.conn.vehicle.getCO2Emission(v))
                    assert co2 >= 0
                    return {"av_route_command_accepted": True, "route_edges": len(old),
                            "co2_mg_s": co2, "note": "route command uses valid remaining path; alternate-route benefit not assessed",
                            "vehicle_types": list(tr.env.conn.vehicletype.getIDList()),
                            "tls_count": len(tr.env.conn.trafficlight.getIDList())}
            raise AssertionError("No AV found in first 100 seconds")
        finally:
            tr.env.close()
    def checkpoints():
        files = list((ROOT / "results/raw").glob("**/model_final.pt"))
        assert files, "No final model checkpoints"
        tested=[]
        for f in files:
            if not any(x in str(f) for x in ["bh_mtcrl_v3", "mt_no_behavior_v3", "independent_v3"]):
                continue
            algo = f.parents[1].name.removesuffix("_v3")
            tr = Trainer(config(), algo=algo, seed=987, out_dir=str(ROOT / "results/preparation_smoke/load"))
            try:
                tr.load(str(f))
                tested.append({"file": str(f.relative_to(ROOT)), "episode": tr.episode})
            finally:
                tr.env.close()
        assert tested
        return tested
    check("sumo_network_four_types_av_route_and_co2", inspect_runtime)
    for algo in ["fixed_time", "max_pressure", "mp_ecoroute"]:
        check(algo + "_300s", lambda algo=algo: run(algo))
    check("ppo_route_mappo_signal_one_episode_300s", lambda: run("independent", training=True))
    check("existing_checkpoint_load", checkpoints)
    out=ROOT/"SMOKE_TEST_RESULTS.json"
    out.write_text(json.dumps({"duration_s":300,"training_episodes":1,"purpose":"execution only, not performance","checks":rows},indent=2,default=str),encoding="utf-8")
    report=["# Preparation Smoke Test", "300 s, seed 987; no performance claims. Historical results are not overwritten."]
    report += [f"- {r['check']}: {r['status']} ({r['wall_s']} s)" for r in rows]
    report += ["Signal safety relies on existing SignalController; a separate formal transition-invariant test is still needed.", "Multi-process, Linux and CUDA were not tested. Routing acceptance is tested on an existing valid route."]
    (ROOT/"SMOKE_TEST_REPORT.md").write_text("\n".join(report),encoding="utf-8")

if __name__ == "__main__":
    with (ROOT/"SMOKE_TEST_LOG.txt").open("w",encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            main()
