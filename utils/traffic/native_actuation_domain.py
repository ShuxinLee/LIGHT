"""H34 direct native-signal support with explicit invariant-movement alarms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

from utils.traffic.service_deficit_ppo import GovernorSettings, MovementStatus, governor_mask

DIRECT = "DIRECT_SIGNAL_CONTROL"
INVARIANT = "INVARIANT_PERMISSIVE_NO_SIGNAL_FOES"
UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class ActuationDomain:
    movement: str
    tls: str
    link_index: int
    junction_index: int
    incoming: str
    receiver: str
    via: str
    states: tuple[str, ...]
    protected: tuple[int, ...]
    service: tuple[int, ...]
    foes: tuple[int, ...]
    response: tuple[int, ...]
    role: str


def set_bits(value: str, width: int) -> tuple[int, ...]:
    if len(value) != width or set(value) - {"0", "1"}:
        raise ValueError("complete native request bitset required")
    return tuple(index for index, bit in enumerate(reversed(value)) if bit == "1")


def classify(states: Sequence[str], foes: Sequence[int], response: Sequence[int]) -> str:
    if len(states) != 4 or any(s not in "rGgs" for s in states):
        return UNSUPPORTED
    if len(set(states)) > 1 and "G" in states:
        return DIRECT
    if tuple(states) == ("s",) * 4 and not foes and not response:
        return INVARIANT
    return UNSUPPORTED


def read_domain(path: Path) -> dict[str, ActuationDomain]:
    tree = ET.parse(path).getroot()
    external_edges = {e.attrib["id"]: e for e in tree.findall("edge") if e.attrib.get("function", "") != "internal"}
    connections = [c.attrib for c in tree.findall("connection") if c.attrib["from"] in external_edges]
    junctions = {j.attrib["id"]: j for j in tree.findall("junction")}
    result: dict[str, ActuationDomain] = {}
    for logic in tree.findall("tlLogic"):
        tls = logic.attrib["id"]
        if tls not in junctions:
            raise ValueError("joined or ambiguous TLS unsupported")
        phases = [p.attrib["state"] for p in logic.findall("phase") if "y" not in p.attrib["state"] and ("G" in p.attrib["state"] or "g" in p.attrib["state"])]
        if len(phases) != 4 or len({len(p) for p in phases}) != 1:
            raise ValueError("four complete original green states required")
        node = junctions[tls]
        ordered = []
        for lane in node.attrib["incLanes"].split():
            edge, lane_index = lane.rsplit("_", 1)
            ordered.extend(c for c in connections if c["from"] == edge and c["fromLane"] == lane_index)
        requests = {int(r.attrib["index"]): r.attrib for r in node.findall("request")}
        if set(requests) != set(range(len(ordered))):
            raise ValueError("junction request/connection indexing incomplete")
        for junction_index, c in enumerate(ordered):
            if c.get("tl") != tls or external_edges[c["from"]].attrib["to"] != tls:
                raise ValueError("mixed TLS or uncontrolled source link unsupported")
            index = int(c["linkIndex"])
            key = f"{tls}:{index}"
            if key in result or index >= len(phases[0]) or not c.get("via"):
                raise ValueError("ambiguous native signal group/internal mapping")
            states = tuple(p[index] for p in phases)
            request = requests[junction_index]
            foes, response = set_bits(request["foes"], len(ordered)), set_bits(request["response"], len(ordered))
            if not set(response) <= set(foes):
                raise ValueError("priority request not contained in native foes")
            result[key] = ActuationDomain(key, tls, index, junction_index,
                f"{c['from']}_{c['fromLane']}", f"{c['to']}_{c['toLane']}", c["via"], states,
                tuple(a for a, s in enumerate(states) if s == "G"),
                tuple(a for a, s in enumerate(states) if s in "Ggs"), foes, response,
                classify(states, foes, response))
        if {int(c["linkIndex"]) for c in ordered} != set(range(len(phases[0]))):
            raise ValueError("native phase/link coverage incomplete")
    if not result:
        raise ValueError("empty native signal network")
    return result


@dataclass(frozen=True)
class DomainSupport:
    allowed: tuple[bool, bool, bool, bool]
    reason: str
    urgent_movement: str | None
    invariant_alarms: tuple[dict[str, object], ...]


def domain_support(movements: Sequence[MovementStatus], domains: Mapping[str, ActuationDomain],
                   current_action: int, green_age: float, settings: GovernorSettings,
                   *, yellow_target: int | None = None) -> DomainSupport:
    if not movements or len({m.movement for m in movements}) != len(movements):
        raise ValueError("complete unique current movement set required")
    keys = {m.movement for m in movements}
    if any(k not in domains for k in keys):
        raise ValueError("current movement absent from frozen actuation map")
    nodes = {domains[k].tls for k in keys}
    if len(nodes) != 1 or keys != {k for k, d in domains.items() if d.tls in nodes}:
        raise ValueError("whole native node domain required")
    direct, alarms = [], []
    for movement in movements:
        domain = domains[movement.movement]
        if (movement.service_actions != domain.service or movement.protected_actions != domain.protected
                or classify(domain.states, domain.foes, domain.response) != domain.role):
            raise ValueError("runtime role/action mapping differs from registered source")
        if domain.role == DIRECT:
            direct.append(movement)
        elif domain.role == INVARIANT:
            if movement.stopped_count:
                alarms.append({"movement": movement.movement, "stopped_count": movement.stopped_count,
                    "no_discharge_seconds": movement.no_discharge_seconds,
                    "oldest_stopped_seconds": movement.oldest_stopped_seconds,
                    "receiver_occupancy": movement.receiver_occupancy,
                    "deadline_exceeded": movement.no_discharge_seconds >= settings.service_deadline_seconds,
                    "receiver_exceeded": movement.receiver_occupancy >= settings.receiver_block_threshold,
                    "reason": "NO_DIRECT_SIGNAL_LEVER_NOT_SERVICE_GUARANTEE"})
        else:
            raise ValueError("unsupported native actuation role")
    if not direct:
        raise ValueError("no directly controlled native movements for this governor")
    selected = governor_mask(direct, current_action, green_age, settings, yellow_target=yellow_target)
    return DomainSupport(selected.allowed, "DIRECT_DOMAIN:" + selected.reason,
                         selected.urgent_movement, tuple(alarms))
