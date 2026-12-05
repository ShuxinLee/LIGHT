"""Explicit independent causal event/clock/count formulas on software fixtures."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from scripts.check_h33_causal_source import ROOT, verify
from utils.traffic.h33_causal_telemetry import CausalTelemetry, NativeMovement, incoming_metrics, runtime_layout
from utils.traffic.service_deficit_ppo import GovernorSettings


def run(output: Path) -> dict[str, Any]:
    started = time.monotonic()
    registration = json.loads((output / "registration.json").read_text())
    cfg = registration["settings"]
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    net = ET.parse(ROOT / cfg["network_file"]).getroot()
    phases = {tl.attrib["id"]: [p.attrib["state"] for p in tl.findall("phase") if "G" in p.attrib["state"]]
              for tl in net.findall("tlLogic")}
    links: dict[str, Any] = {}
    for tls in phases:
        values = sorted([c.attrib for c in net.findall("connection") if c.attrib.get("tl") == tls], key=lambda c: int(c["linkIndex"]))
        check("static_dense_link_indices_" + tls, [int(c["linkIndex"]) for c in values] == list(range(len(values))))
        links[tls] = [((c["from"] + "_" + c["fromLane"], c["to"] + "_" + c["toLane"], c["via"]),) for c in values]
    nodes = [SimpleNamespace(id=tls, green_phases=[SimpleNamespace(state=p) for p in values]) for tls, values in phases.items()]
    edges = {lane.attrib["id"]: edge.attrib["id"] for edge in net.findall("edge") for lane in edge.findall("lane")}
    fake = SimpleNamespace(trafficlight=SimpleNamespace(getControlledLinks=lambda tls: links[tls]),
                           lane=SimpleNamespace(getEdgeID=lambda lane: edges[lane]))
    layout = runtime_layout(fake, nodes)
    check("16_nodes_192_actual_static_connections", len(nodes) == 16 and len(layout) == 192)
    for m in layout:
        check("service_" + m.key, m.service == tuple(a for a, p in enumerate(phases[m.tls]) if p[m.index] in ("G", "g", "s")))
        check("protected_" + m.key, m.protected == tuple(a for a, p in enumerate(phases[m.tls]) if p[m.index] == "G"))
        check("receiver_" + m.key, links[m.tls][m.index][0] == (m.incoming, m.receiver, m.via))
    (output / "static_runtime_layout_fixture.json").write_text(json.dumps([asdict(m) for m in layout], indent=2))

    # Reference calculations are written here, not rebuilt by production observer.
    one = NativeMovement("J", 0, "in_0", "out_0", ":J_0", "in", (0,), (0,))
    observer = CausalTelemetry([one], GovernorSettings(10., 120., .9))
    rng = np.random.default_rng(cfg["software_seed"])
    previous: dict[str, Any] | None = None
    duration = {str(i): 0. for i in range(6)}
    origin = None
    totals = 0
    for t in range(24):
        vehicles = {}
        for i in range(6):
            # Each vehicle has a separate known crossing then disappearance cycle.
            phase = (t + i) % 8
            lane = "in_0" if phase < 5 else ":J_0" if phase == 5 else "out_0"
            edge = "in" if phase < 5 else ":J" if phase == 5 else "out"
            if phase == 7:
                continue
            speed = 0. if phase < 3 else 12.
            vehicles[str(i)] = {"lane": lane, "edge": edge, "speed": speed,
                                 "position": 1., "style": None if i == 0 else i % 3,
                                 "type": "synthetic", "first_tls": ["J", 0, 10., "G"] if edge == "in" else None}
        now = t * .5
        current = {"time": now, "vehicles": vehicles,
                   "lanes": {lane: {"ids": [v for v, d in vehicles.items() if d["lane"] == lane],
                                     "length": 100., "speed_limit": 10., "occupancy_percent": float(rng.uniform(0, 100))}
                             for lane in ("in_0", "out_0")}, "phases": {}}
        discharged = 0
        if previous is not None:
            for v, row in vehicles.items():
                before = previous["vehicles"].get(v)
                if before and before["edge"] == "in" and row["lane"] in (":J_0", "out_0"):
                    discharged += 1
                if before and before["speed"] < .1 and row["speed"] < .1:
                    duration[v] += .5
        queued = [v for v, row in vehicles.items() if row["edge"] == "in" and row["speed"] < .1]
        if not queued:
            origin = None
        elif origin is None or discharged:
            origin = now
        expected_age = 0 if origin is None else now - origin
        encoded = observer.observe(current)
        check(f"discharge_{t}", encoded["discharged"]["J:0"] == discharged)
        totals += discharged
        check(f"clock_{t}", encoded["service_ages"]["J:0"] == expected_age)
        check(f"queue_{t}", encoded["queue"]["J:0"] == len(queued))
        for v in vehicles:
            check(f"observed_stopped_{t}_{v}", encoded["observed_stopped_seconds"][v] == duration[v])
        expected = np.zeros(12)
        for v in queued:
            label = vehicles[v]["style"]
            if label is not None:
                for k in range(3):
                    expected[k] += min(duration[v] / 120, 1) * ((label == k) - 1 / 3)
        expected /= max(1, len(queued))
        check(f"label_feature_{t}", np.allclose(encoded["behavior"]["J"], expected, atol=1e-9))
        check(f"receiver_units_{t}", encoded["status"]["J"][0].receiver_occupancy == current["lanes"]["out_0"]["occupancy_percent"] / 100)
        speeds = [row["speed"] for row in vehicles.values() if row["lane"] == "in_0"]
        metrics = incoming_metrics(current, {"J": [["in_0"]]})
        expected_delay = 0 if not speeds else 1 - sum(speeds) / len(speeds) / 10
        check(f"metric_queue_{t}", metrics["queue"] == sum(s < .1 for s in speeds))
        check(f"metric_signed_delay_{t}", abs(metrics["delay"] - expected_delay) < 1e-12)
        previous = current
    check("nonempty_actual_crossing_fixture", totals > 0)
    verify(registration["protected_hashes"])
    verify(registration["source_hashes"])
    check("all_protected_and_registered_hashes", True)
    result = {"status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
              "checks_passed": sum(c["passed"] for c in checks),
              "checks_failed": sum(not c["passed"] for c in checks),
              "static_movements": len(layout), "source_fixture_ticks": 24, "actual_simulation_ticks": 0,
              "wall_seconds": time.monotonic() - started, "checks": checks}
    (output / "independent_review.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "independent_review.json").exists():
        raise RuntimeError("review already completed; do not overwrite")
    result = run(args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
