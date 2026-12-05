"""Source-only registration and independently expressed bound arithmetic."""
from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h33_live_gate import digest, save_new, stamp
from utils.traffic.individual_response_exclusion import upper_distance


def main() -> None:
    output = ROOT / "outputs/behavior_signal_summary/dbh_h37/source_v1"
    output.mkdir(parents=True, exist_ok=False)
    old_path = ROOT / "outputs/behavior_signal_summary/dbh_h36/prediction_v1/registration.json"
    old = json.loads(old_path.read_text())
    protected = {}
    for group in ("hashes", "protected_hashes", "library_hashes"):
        protected.update(old[group])
    protected[str(old_path.relative_to(ROOT))] = digest(old_path)
    for name in ("controller_result.json", "prediction_decision.json"):
        path = old_path.parent / name
        if path.exists():
            protected[str(path.relative_to(ROOT))] = digest(path)
    sources = [ROOT / name for name in (
        "utils/traffic/individual_response_exclusion.py",
        "tests/test_individual_response_exclusion.py", "scripts/check_h37_source.py",
        "experiments/h37-individual-response-exclusion/protocol_source_v1.md")]
    libraries = [importlib.import_module(n) for n in ("numpy", "libsumo", "libsumo._libsumo")]
    registration = {"registered_utc": stamp(), "protected_hashes": protected,
                    "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources},
                    "library_hashes": {m.__file__: digest(Path(m.__file__)) for m in libraries},
                    "simulation_ticks_authorized": 0, "fit_updates_authorized": 0}
    save_new(output / "registration.json", registration)
    checks, failures = 0, []

    def check(category: str, passed: bool) -> None:
        nonlocal checks
        checks += 1
        if not passed:
            failures.append(category)

    for name, expected in protected.items():
        check("old_immutable_sha:" + name, digest(Path(name) if name.startswith("/") else ROOT / name) == expected)
    network = ROOT / "data/raw_data/changsha4x4/changsha4x4.net.xml"
    route = ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml"
    net, demand = ET.parse(network).getroot(), ET.parse(route).getroot()
    edges = {c.attrib["from"] for c in net.findall("connection") if "tl" in c.attrib}
    lane_groups = [[l.attrib for l in e.findall("lane")] for e in net.findall("edge") if e.attrib["id"] in edges]
    types = [t.attrib for t in demand.findall("vType")]
    lanes = [l for group in lane_groups for l in group]
    check("all16_64incoming_192lanes", len(net.findall("tlLogic")) == 16 and len(edges) == 64 and len(lanes) == 192)
    check("equal_edge_lane_geometry", all(len({(l["length"], l["speed"]) for l in group}) == 1 for group in lane_groups))
    check("source_max_acceleration", max(float(t["accel"]) for t in types) == 3.)
    check("source_max_speed", max(float(t["maxSpeed"]) for t in types) == 25.)
    check("new_entry_cannot_reach_within10", min(float(l["length"]) for l in lanes) > 25. * 10.5)
    check("native_default_krauss", all("carFollowModel" not in t for t in types))
    check("no_custom_departure_or_individual_overrides", all(not any(k in v.attrib for k in
          ("departPos", "departSpeed", "speedFactor")) and not v.findall("stop") for v in demand.findall("vehicle")))
    check("no_flows_trips_or_route_stops", not demand.findall("flow") and not demand.findall("trip") and not demand.findall("stop"))
    import libsumo
    check("installed_pinned_libsumo", libsumo.getVersion()[1] == "SUMO 1.19.0")
    for name in ("getAccel", "getMaxSpeed", "getSpeedFactor", "getAllowedSpeed"):
        check("current_getter:" + name, callable(getattr(libsumo.vehicle, name, None)))
    banned = {"setRoute", "setRouteID", "rerouteTraveltime", "changeTarget", "setSpeed", "setAcceleration",
              "changeLane", "saveState", "loadState", "getLoadedIDList", "getFollowSpeed", "getStopSpeed"}
    tree = ast.parse(sources[0].read_text())
    check("no_mutation_or_oracle", not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                                           and n.func.attr in banned for n in ast.walk(tree)))
    for speed in (0., .1, 1., 5., 13.89, 20., 25., 26.):
        for accel in (1.8, 2.4, 3.):
            for maximum in (20., 25.):
                cap = max(speed, maximum)
                independent = .5 * sum(min(cap, speed + accel * .5 * j) for j in range(1, 21))
                check("explicit_discrete_sum", abs(upper_distance(speed, accel, maximum) - independent) < 1e-9)
    tests = subprocess.run([sys.executable, "-m", "unittest", "tests.test_individual_response_exclusion", "-v"],
                           cwd=ROOT, capture_output=True, text=True, timeout=180)
    (output / "tests.log").write_text(tests.stdout + tests.stderr)
    check("all_fixture_tests", tests.returncode == 0)
    for path in sources:
        check("source_freeze", digest(path) == registration["source_hashes"][str(path.relative_to(ROOT))])
    report = {"status": "SOURCE_PASS" if not failures else "SOURCE_FAIL", "checks": checks,
              "failures": failures, "source_min_incoming_length_m": min(float(l["length"]) for l in lanes),
              "source_entry_distance_guard_m": 262.5, "simulation_ticks": 0,
              "traffic_authorized": False, "control_gain_established": False, "finished_utc": stamp()}
    save_new(output / "source_result.json", report)
    print(json.dumps(report))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
