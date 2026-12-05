"""Independent sumolib native-request mapping and explicit support fixtures."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(output: Path) -> None:
    import sumolib
    from utils.traffic.native_actuation_domain import domain_support, read_domain
    from utils.traffic.service_deficit_ppo import GovernorSettings, MovementStatus, GovernorInfeasible
    cfg = json.loads((ROOT / "experiments/h34-native-actuation-domain/settings_source_v1.json").read_text())
    path = ROOT / cfg["network_file"]
    raw = ET.parse(path).getroot()
    junctions = {j.attrib["id"]: j for j in raw.findall("junction")}
    phase_states = {t.attrib["id"]: [p.attrib["state"] for p in t.findall("phase") if "y" not in p.attrib["state"] and ("G" in p.attrib["state"] or "g" in p.attrib["state"])] for t in raw.findall("tlLogic")}
    net = sumolib.net.readNet(str(path), withInternal=True)
    production = read_domain(path)
    checks = []
    reference = {}
    for edge in net.getEdges():
        if edge.getFunction() == "internal":
            continue
        for lane in edge.getLanes():
            for connection in lane.getOutgoing():
                tls = connection.getTLSID()
                if not tls:
                    continue
                link, junction_index = connection.getTLLinkIndex(), connection.getJunctionIndex()
                key = f"{tls}:{link}"
                node = connection.getJunction()
                request = next(r.attrib for r in junctions[node.getID()].findall("request") if int(r.attrib["index"]) == junction_index)
                foes = [i for i in range(len(request["foes"])) if node.areFoes(junction_index, i)]
                response = [i for i, bit in enumerate(request["response"][::-1]) if bit == "1"]
                characters = [p[link] for p in phase_states[tls]]
                direct = len(set(characters)) > 1 and "G" in characters
                invariant = characters == ["s"] * 4 and not foes and not response
                role = "DIRECT_SIGNAL_CONTROL" if direct else "INVARIANT_PERMISSIVE_NO_SIGNAL_FOES" if invariant else "UNSUPPORTED"
                reference[key] = {"junction_index": junction_index, "incoming": connection.getFromLane().getID(),
                    "receiver": connection.getToLane().getID(), "via": connection.getViaLaneID(), "states": characters,
                    "foes": foes, "response": response, "role": role,
                    "protected": [a for a, c in enumerate(characters) if c == "G"],
                    "service": [a for a, c in enumerate(characters) if c in "Ggs"]}
                observed = asdict(production[key])
                for field, expected in reference[key].items():
                    value = observed[field]
                    checks.append({"key": key, "field": field, "pass": (list(value) if isinstance(value, tuple) else value) == expected})
    checks.append({"field": "complete_reference_keys", "pass": set(reference) == set(production)})
    counts = {role: sum(row["role"] == role for row in reference.values()) for role in ("DIRECT_SIGNAL_CONTROL", "INVARIANT_PERMISSIVE_NO_SIGNAL_FOES", "UNSUPPORTED")}
    checks += [{"field": "registered_expected_total", "pass": len(reference) == cfg["expected_connections"]},
               {"field": "registered_expected_direct", "pass": counts["DIRECT_SIGNAL_CONTROL"] == cfg["expected_direct_connections"]},
               {"field": "registered_expected_invariant", "pass": counts["INVARIANT_PERMISSIVE_NO_SIGNAL_FOES"] == cfg["expected_invariant_permissive_connections"]},
               {"field": "no_unsupported_role", "pass": counts["UNSUPPORTED"] == 0}]
    settings = GovernorSettings(10., 120., .9)
    node_ids = sorted(phase_states)
    # Deterministic state fixtures cover every native node, action and a blocking case.
    for tls in node_ids:
        local = [d for d in production.values() if d.tls == tls]
        for variant in range(12):
            rows = [MovementStatus(d.movement, d.service, d.protected, int((d.link_index + variant) % 3 != 0),
                float(110 + (d.link_index + variant) % 40), float(130 + d.link_index),
                .95 if variant == 11 else .1) for d in local]
            direct_rows = [r for r in rows if reference[r.movement]["role"] == "DIRECT_SIGNAL_CONTROL"]
            expected_mask = [True] * 4
            for r in direct_rows:
                if r.stopped_count and r.receiver_occupancy >= .9:
                    for a in reference[r.movement]["service"]:
                        expected_mask[a] = False
            urgent = sorted((r for r in direct_rows if r.stopped_count and r.no_discharge_seconds >= 120), key=lambda r: (-r.no_discharge_seconds, r.movement))
            infeasible = not any(expected_mask)
            if not infeasible and urgent:
                expected_mask = [expected_mask[a] and a in reference[urgent[0].movement]["protected"] for a in range(4)]
                infeasible = not any(expected_mask)
            try:
                observed = domain_support(rows, production, variant % 4, 20., settings)
                checks.append({"node": tls, "fixture": variant, "field": "explicit_support", "pass": not infeasible and list(observed.allowed) == expected_mask})
                expected_alarms = [r for r in rows if reference[r.movement]["role"] == "INVARIANT_PERMISSIVE_NO_SIGNAL_FOES" and r.stopped_count]
                checks.append({"node": tls, "fixture": variant, "field": "complete_invariant_alarm_keys", "pass": [a["movement"] for a in observed.invariant_alarms] == [r.movement for r in expected_alarms]})
            except GovernorInfeasible:
                checks.append({"node": tls, "fixture": variant, "field": "expected_direct_infeasible", "pass": infeasible})
    report = {"status": "PASS" if all(c["pass"] for c in checks) else "FAIL", "checks_passed": sum(c["pass"] for c in checks),
              "checks_failed": sum(not c["pass"] for c in checks), "checks": checks, "reference": reference,
              "role_counts": counts, "actual_traffic_ticks": 0, "physical_safety_or_control_benefit": False}
    with (output / "independent_review.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({k: report[k] for k in ("status", "checks_passed", "checks_failed", "role_counts")}))
    if report["checks_failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
