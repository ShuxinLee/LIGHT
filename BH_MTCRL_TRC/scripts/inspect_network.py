import os, sys, json, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMO_HOME = os.environ.get("SUMO_HOME", r"D:\SUMO\sumo-1.23.1")
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
import sumolib

NET = os.path.join(ROOT, "data", "raw", "changsha4x4", "changsha4x4.net.xml")
ROU = os.path.join(ROOT, "data", "raw", "changsha4x4", "changsha4x4.rou.xml")

net = sumolib.net.readNet(NET, withInternal=False)
nodes = net.getNodes()
edges = net.getEdges()
tls = net.getTrafficLights()
print("nodes", len(nodes), "edges", len(edges), "tls", len(tls))
degs = collections.Counter()
for n in nodes:
    degs[(len(n.getIncoming()), len(n.getOutgoing()))] += 1
print("degree(in,out) histogram", dict(degs))
print("tls ids", [t.getID() for t in tls])
for t in tls[:3]:
    progs = t.getPrograms()
    for pid, prog in progs.items():
        phases = prog.getPhases()
        print(t.getID(), pid, "nphases", len(phases), "cycle", sum(p.duration for p in phases),
              [(p.state, p.duration) for p in phases][:12])

# edge length stats
ls = sorted(e.getLength() for e in edges)
print("edge length min/median/max", ls[0], ls[len(ls)//2], ls[-1])
# lane counts
print("total lanes", sum(len(e.getLanes()) for e in edges))
print("speed limits", sorted(set(e.getSpeed() for e in edges)))

# demand
import xml.etree.ElementTree as ET
ctx = ET.iterparse(ROU, events=("end",))
nveh = 0
types = collections.Counter()
departs = []
edges_used = collections.Counter()
for ev, el in ctx:
    if el.tag == "vehicle":
        nveh += 1
        types[el.get("type")] += 1
        departs.append(float(el.get("depart")))
        r = el.find("route")
        if r is not None:
            edges_used[r.get("edges").split()[0]] += 1
        el.clear()
print("vehicles", nveh, "types", dict(types))
print("depart range", min(departs), max(departs))
print("top origins", edges_used.most_common(10))
print("n distinct origins", len(edges_used))
