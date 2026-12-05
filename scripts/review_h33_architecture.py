"""Independent equations and unchanged static-input review; never launch SUMO."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import torch

from utils.traffic.service_deficit_ppo import (
    GovernorInfeasible, GovernorSettings, MovementStatus, ServiceClock,
    ServiceDeficitModel, QueueVehicle, clipped_policy_loss, governor_mask,
    label_urgency, masked_distribution, permute_current_vehicles,
)


ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output: Path) -> dict[str, Any]:
    start = time.monotonic()
    registration = json.loads((output / "registration.json").read_text())
    settings = registration["settings"]
    torch.set_num_threads(1)
    torch.manual_seed(settings["software_seed"])
    rng = np.random.default_rng(settings["software_seed"])
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    frozen = GovernorSettings(settings["minimum_green_seconds"],
                              settings["service_deadline_seconds"],
                              settings["receiver_block_threshold"])
    # Explicit probability/gradient reference does not invoke the production loss.
    for i in range(120):
        raw = rng.normal(size=(3, 4))
        mask = rng.random((3, 4)) > .4
        mask[:, 0] = True
        logits = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        allowed = torch.tensor(mask)
        distribution = masked_distribution(logits, allowed)
        probs = np.zeros_like(raw)
        for row in range(3):
            weights = np.exp(raw[row, mask[row]] - raw[row, mask[row]].max())
            probs[row, mask[row]] = weights / weights.sum()
        entropy = np.asarray([-sum(p * math.log(p) for p in row if p > 0) for row in probs])
        check(f"probabilities_{i}", np.allclose(distribution.probs.detach(), probs, atol=1e-12, rtol=1e-12))
        check(f"entropy_{i}", np.allclose(distribution.entropy().detach(), entropy, atol=1e-12, rtol=1e-12))
        actions = np.asarray([rng.choice(np.flatnonzero(row)) for row in mask])
        old_logp = np.log(probs[np.arange(3), actions]) + rng.normal(0, .25, 3)
        advantages = rng.normal(size=3)
        ratio = np.exp(np.log(probs[np.arange(3), actions]) - old_logp)
        reference = -np.minimum(ratio * advantages, np.clip(ratio, .8, 1.2) * advantages).mean()
        loss = clipped_policy_loss(logits, allowed, torch.tensor(actions, dtype=torch.long),
                                   torch.tensor(old_logp), torch.tensor(advantages), .2)
        check(f"clipped_objective_{i}", math.isclose(float(loss.detach()), reference, abs_tol=1e-12))
        loss.backward()
        expected_gradient = np.zeros_like(raw)
        for row in range(3):
            unclipped_active = ((advantages[row] >= 0 and ratio[row] < 1.2)
                                or (advantages[row] < 0 and ratio[row] > .8))
            if unclipped_active:
                onehot = np.eye(4)[actions[row]]
                expected_gradient[row] = -advantages[row] * ratio[row] * (onehot - probs[row]) / 3
        check(f"gradient_{i}", np.allclose(logits.grad.numpy(), expected_gradient, atol=1e-12, rtol=1e-12))

    # Exhaustive small physical states with an independent support specification.
    for block in range(16):
        for current in range(4):
            for age in (0., 10., 130.):
                for overdue in (None, 0, 2):
                    values = [MovementStatus(str(a), (a,), (a,), 1,
                                             120. if a == overdue else 0., 0.,
                                             1. if (block >> a) & 1 else 0.) for a in range(4)]
                    reference = [not bool((block >> a) & 1) for a in range(4)]
                    infeasible = not any(reference)
                    if not infeasible and age < 10:
                        infeasible = not reference[current]
                        reference = [a == current for a in range(4)]
                    elif not infeasible and overdue is not None:
                        infeasible = not reference[overdue]
                        reference = [a == overdue for a in range(4)]
                    try:
                        actual = governor_mask(values, current, age, frozen).allowed
                        matched = not infeasible and actual == tuple(reference)
                    except GovernorInfeasible:
                        matched = infeasible
                    check(f"support_{block}_{current}_{age}_{overdue}", matched)

    clock = ServiceClock(["m"])
    counter_origin: float | None = None
    for i, (queued, discharged) in enumerate(((2, 0), (2, 0), (2, 1), (0, 1), (4, 0), (3, 0))):
        now = float(i * 10)
        if queued == 0:
            counter_origin = None
        elif counter_origin is None or discharged:
            counter_origin = now
        expected = 0 if counter_origin is None else now - counter_origin
        check(f"clock_{i}", clock.observe(now, {"m": queued}, {"m": discharged})["m"] == expected)

    vehicles = [QueueVehicle(str(i), (i % 4,), i * 10, None if i % 5 == 0 else i % 3) for i in range(20)]
    expected_labels = np.zeros((4, 3))
    for action in range(4):
        selected = [v for v in vehicles if action in v.service_actions]
        for v in selected:
            if v.style is not None:
                for label in range(3):
                    expected_labels[action, label] += min(v.stopped_seconds_observed / 120, 1) * ((v.style == label) - 1 / 3)
        expected_labels[action] /= max(1, len(selected))
    check("causal_label_equation", np.allclose(label_urgency(vehicles, 120), expected_labels, atol=1e-8))
    for i in range(20):
        other = permute_current_vehicles(vehicles, rng)
        check(f"permutation_multiset_{i}", sorted(v.style for v in vehicles if v.style is not None)
              == sorted(v.style for v in other if v.style is not None))
        check(f"permutation_physics_missing_{i}", all(
            (a.vehicle, a.service_actions, a.stopped_seconds_observed, a.style is None)
            == (b.vehicle, b.service_actions, b.stopped_seconds_observed, b.style is None)
            for a, b in zip(vehicles, other)))

    neutral = ServiceDeficitModel(16, 128, behavior_enabled=False)
    behavior = ServiceDeficitModel(16, 128, behavior_enabled=True)
    permutation = ServiceDeficitModel(16, 128, behavior_enabled=True)
    for model in (behavior, permutation):
        model.load_state_dict(neutral.state_dict())
    common, labels = torch.randn(10, 28), torch.randn(10, 12)
    outputs = [model(common, labels) for model in (neutral, behavior, permutation)]
    for i in (1, 2):
        check(f"initial_actor_critic_parity_{i}", all(torch.equal(a, b) for a, b in zip(outputs[0], outputs[i])))
        check(f"initial_tensor_parity_{i}", all(torch.equal(a, b) for a, b in
              zip(neutral.state_dict().values(), (behavior, permutation)[i - 1].state_dict().values())))
    nominal = sum(p.numel() for p in neutral.parameters())
    check("nominal_parameter_arithmetic", nominal == 42629, {"per_node": nominal, "all16": nominal * 16})

    net = ET.parse(ROOT / settings["network_file"]).getroot()
    tls = net.findall("tlLogic")
    check("static_16_tls", len(tls) == 16, len(tls))
    mapping: list[dict[str, Any]] = []
    for tl in tls:
        phases = tl.findall("phase")
        greens = [(i, phase) for i, phase in enumerate(phases) if "G" in phase.attrib["state"]]
        check("four_native_green_actions_" + tl.attrib["id"], len(greens) == 4 and len(phases) == 8)
        connections = [c for c in net.findall("connection") if c.attrib.get("tl") == tl.attrib["id"]]
        for c in connections:
            index = int(c.attrib["linkIndex"])
            states = [phase.attrib["state"] for _, phase in greens]
            valid_index = all(index < len(s) for s in states)
            check("link_index_" + tl.attrib["id"] + "_" + c.attrib["from"] + "_" + c.attrib["fromLane"], valid_index)
            if valid_index:
                protected = [a for a, s in enumerate(states) if s[index] == "G"]
                permissive = [a for a, s in enumerate(states) if s[index] in ("g", "s")]
                service = sorted(set(protected + permissive))
                check("static_service_" + tl.attrib["id"] + "_" + str(index), bool(service))
                mapping.append({"tls": tl.attrib["id"], "link_index": index,
                                "from_lane": c.attrib["from"] + "_" + c.attrib["fromLane"],
                                "to_lane": c.attrib["to"] + "_" + c.attrib["toLane"],
                                "protected_actions": protected, "permissive_actions": permissive,
                                "service_actions": service})
        for i, p in enumerate(phases):
            if "y" in p.attrib["state"]:
                check("native_yellow_" + tl.attrib["id"] + "_" + str(i), float(p.attrib["duration"]) == 3)
    # Permissive-only links are disclosed, NOT asserted physically controllable.
    static_note = {"mapped_connections": len(mapping),
                   "permissive_only_connections": sum(not m["protected_actions"] for m in mapping),
                   "scope": "STATIC_NOT_RUNTIME_OR_PHYSICAL_SAFETY", "connections": mapping}
    (output / "static_phase_mapping.json").write_text(json.dumps(static_note, indent=2))
    for name, digest in registration["protected_hashes"].items():
        check("unchanged_" + name, sha(ROOT / name) == digest)
    for name, digest in registration["source_hashes"].items():
        check("registered_" + name, sha(ROOT / name) == digest)
    for name, digest in registration["library_hashes"].items():
        check("library_" + name, sha(Path(name)) == digest)
    result = {"status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
              "checks_passed": sum(c["passed"] for c in checks),
              "checks_failed": sum(not c["passed"] for c in checks),
              "wall_seconds": time.monotonic() - start, "nominal_per_node": nominal,
              "nominal_all16": nominal * 16,
              "static_mapped_connections": len(mapping),
              "static_permissive_only_connections": static_note["permissive_only_connections"],
              "simulation_ticks": 0, "traffic_updates": 0,
              "source_only_no_control_effect_or_safety_certificate": True, "checks": checks}
    (output / "independent_review.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "independent_review.json").exists():
        raise RuntimeError("review already exists; never overwrite")
    result = run(args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
