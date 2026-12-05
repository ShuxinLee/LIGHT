import os, sys, time
SUMO_HOME = os.environ["SUMO_HOME"]; sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import traci, traci.constants as tc
NET = r"data\raw\changsha4x4\changsha4x4.net.xml"
ROU = r"data\processed\scenarios\pav0.30_agg0.21_ds1.00_s42.rou.xml"
cmd = [os.path.join(SUMO_HOME, "bin", "sumo.exe"), "-n", NET, "-r", ROU, "--no-warnings", "true",
       "--no-step-log", "true", "--end", "400", "--seed", "42", "--time-to-teleport", "-1"]
traci.start(cmd); c = traci.getConnection()
edges = [e for e in c.edge.getIDList() if not e.startswith(":")]
seen = set()
for step in range(400):
    for v in c.simulation.getDepartedIDList():
        if v not in seen:
            seen.add(v)
            c.vehicle.subscribe(v, [tc.VAR_CO2EMISSION])
    c.simulationStep()
    if step in (100, 200, 300):
        e_sum = 0.0
        neg = 0
        for e in edges:
            v = c.edge.getCO2Emission(e)
            e_sum += v
            if v < 0: neg += 1
        v_sum = sum(d[tc.VAR_CO2EMISSION] for d in c.vehicle.getAllSubscriptionResults().values())
        print(f"t={c.simulation.getTime():.0f} edge_sum={e_sum:.1f} veh_sum={v_sum:.1f} neg_edges={neg} nveh={len(seen)}")
print("total time", c.simulation.getTime())
traci.close()
