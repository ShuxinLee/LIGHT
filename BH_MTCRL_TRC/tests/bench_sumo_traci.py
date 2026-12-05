"""Benchmark: per-step cost of the traci loop used by the BH-MTCRL environment.

Measures the wall-clock cost of (i) bare simulationStep, (ii) TLS phase commits every
5 s, (iii) edge-level CO2 queries every 5 s, and (iv) full vehicle enumeration.
"""
import os
import sys
import time

SUMO_HOME = os.environ.get("SUMO_HOME", r"D:\SUMO\sumo-1.23.1")
os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))

import traci  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NET = os.path.join(ROOT, "data", "raw_data", "changsha4x4", "changsha4x4.net.xml")
ROU = os.path.join(ROOT, "data", "raw_data", "changsha4x4", "changsha4x4.rou.xml")


def main(duration=1200, mode="full"):
    cmd = [
        os.path.join(SUMO_HOME, "bin", "sumo.exe"),
        "-n", NET, "-r", ROU,
        "--no-warnings", "true", "--no-step-log", "true",
        "--begin", "0", "--end", str(duration),
        "--seed", "42",
        "--time-to-teleport", "-1",
    ]
    traci.start(cmd)
    conn = traci.getConnection()
    tls_ids = list(conn.trafficlight.getIDList())
    edge_ids = [e for e in conn.edge.getIDList() if not e.startswith(":")]
    t0 = time.time()
    n_steps = 0
    emis_total = 0.0
    veh_updates = 0
    while conn.simulation.getTime() < duration:
        t = conn.simulation.getTime()
        if int(t) % 5 == 0:
            for tid in tls_ids:
                st = conn.trafficlight.getRedYellowGreenState(tid)
                conn.trafficlight.setRedYellowGreenState(tid, st)
            if mode == "full":
                for e in edge_ids:
                    emis_total += conn.edge.getCO2Emission(e)
                veh_updates += len(conn.vehicle.getIDList())
        conn.simulationStep()
        n_steps += 1
    wall = time.time() - t0
    traci.close()
    print(f"mode={mode} steps={n_steps} wall={wall:.2f}s rt_factor={duration/wall:.1f} "
          f"co2_sum={emis_total:.1f} veh_updates={veh_updates} edges={len(edge_ids)} tls={len(tls_ids)}")


if __name__ == "__main__":
    dur = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    md = sys.argv[2] if len(sys.argv) > 2 else "full"
    main(dur, md)
