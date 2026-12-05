import os, sys, time
SUMO_HOME = os.environ.get("SUMO_HOME", r"D:\SUMO\sumo-1.23.1")
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import traci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NET = os.path.join(ROOT, "data", "raw", "changsha4x4", "changsha4x4.net.xml")
ROU = os.path.join(ROOT, "data", "raw", "changsha4x4", "changsha4x4.rou.xml")

cmd = [os.path.join(SUMO_HOME, "bin", "sumo.exe"), "-n", NET, "-r", ROU,
       "--no-warnings", "true", "--no-step-log", "true", "--begin", "0", "--end", "900",
       "--seed", "42", "--time-to-teleport", "-1"]
traci.start(cmd)
c = traci.getConnection()
seen = set()
res = {}
t0 = time.time()
co2 = 0.0
n_samples = 0
while c.simulation.getTime() < 900:
    for v in c.simulation.getDepartedIDList():
        if v not in seen:
            seen.add(v)
            try:
                c.vehicle.subscribe(v, [traci.constants.VAR_CO2EMISSION, traci.constants.VAR_SPEED])
            except Exception as e:
                print("subscribe failed", v, e)
    if int(c.simulation.getTime()) % 5 == 0:
        r = c.vehicle.getAllSubscriptionResults()
        for vid, d in r.items():
            co2 += d[traci.constants.VAR_CO2EMISSION]
        n_samples += 1
    c.simulationStep()
wall = time.time() - t0
print(f"vehicles={len(seen)} samples={n_samples} wall={wall:.2f}s co2_mg={co2:.0f}")
traci.close()
