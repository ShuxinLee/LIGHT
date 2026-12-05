"""Native configured FixedTime data collector; no learned policy or style input."""
from __future__ import annotations

from typing import Any
from utils.traffic.h29_baseline_adapters import configure_registry


class NativeFixedTimeCollector:
    def __init__(self,world:Any,model:dict,trainer:dict) -> None:
        from agent.fixedtime import FixedTimeAgent
        configure_registry(model,trainer)
        self.world=world
        self.agents=[FixedTimeAgent(world,i) for i in range(len(world.intersections))]
        if len(self.agents)!=16 or any(a.t_fixed!=30 for a in self.agents):
            raise ValueError("registered native fixed30 all16 collector required")

    def reset(self,training:bool) -> None:
        if training:
            raise ValueError("collection does not authorize policy updates")
        for agent in self.agents:
            agent.reset()

    def act(self) -> tuple[list[int],dict[str,Any]]:
        actions=[int(a.get_action(a.get_ob(),a.get_phase(),test=True)) for a in self.agents]
        return actions,{"t_fixed":30,"native_lane_count":self.world.get_info("lane_count"),
            "phase_age":[a.inter_obj.current_phase_time for a in self.agents],
            "phase":[a.inter_obj.current_phase for a in self.agents]}
