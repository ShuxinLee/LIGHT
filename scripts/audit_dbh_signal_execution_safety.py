"""Characterize existing yellow-time execution without changing code or running SUMO."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def characterize_switch(timer: float, current_phase: int, requested_phase: int) -> dict[str, Any]:
    from world.world_sumo import Intersection

    calls: list[dict[str, Any]] = []
    inter = SimpleNamespace(world=SimpleNamespace(strict_signal_transition=False),
                            current_phase_time=timer, yellow_phase_time=3.0,
                            current_phase=current_phase, virtual_phase=current_phase)
    inter.get_current_phase = lambda: inter.current_phase

    def change(phase: int) -> None:
        calls.append({"method": "_change_phase", "phase": phase})
        inter.current_phase = phase

    def prepare(phase: int) -> None:
        calls.append({"method": "prep_phase", "phase": phase})

    inter._change_phase = change
    inter.prep_phase = prepare
    Intersection.pseudo_step(inter, requested_phase)
    return {"initial_phase_time": timer, "initial_phase": current_phase,
            "requested_phase": requested_phase, "calls": calls,
            "timer_after": inter.current_phase_time, "phase_after": inter.current_phase,
            "yellow_preparation_called": any(c["method"] == "prep_phase" for c in calls),
            "direct_green_switch": current_phase != requested_phase and any(
                c["method"] == "_change_phase" and c["phase"] == requested_phase for c in calls)}


def audit() -> dict[str, Any]:
    source = ROOT / "world/world_sumo.py"
    before = hashlib.sha256(source.read_bytes()).hexdigest().upper()
    cases = [characterize_switch(10, 0, 1), characterize_switch(20, 1, 2),
             characterize_switch(30, 2, 3), characterize_switch(10, 1, 1)]
    if hashlib.sha256(source.read_bytes()).hexdigest().upper() != before:
        raise ValueError("audit altered original world source")
    bypass = all(c["direct_green_switch"] and not c["yellow_preparation_called"] for c in cases[:3])
    return {"status": "CONFIRMED_YELLOW_PREPARATION_BYPASS" if bypass else "REVIEW_REQUIRED",
            "world_source_sha256": before, "cases": cases,
            "audit_type": "unit_characterization_of_existing_method_NOT_new_simulation",
            "source_unchanged": True, "collision_causation_proven": False,
            "note": "Once the timer exceeds yellow duration, the first branch directly changes phase. The reset condition inside the else branch is unreachable for a finite timer."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    output = (ROOT / args.output).resolve()
    output.relative_to(ROOT)
    result = audit()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
