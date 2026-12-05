"""Source-known planning replay uses real native source methods, no live engine."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from utils.traffic.source_scaled_long_arrival import source_horizon,fixedtime_plan_frames,planned_availability,long_arrival_inputs


def native_reference(phase:dict,greens:list[str],horizon:float=80.) -> list[dict]:
    from world.world_sumo import Intersection
    from agent.fixedtime import FixedTimeAgent
    clock=SimpleNamespace(phases=list(range(4)),world=SimpleNamespace(step_length=.5),
        yellow_phase_time=3.,_strict_green_action=phase["green"],_strict_transition_target=None,
        _strict_transition_elapsed=0.,current_phase=phase["green"],current_phase_time=phase["phase_age"],
        native_state=phase["state"],yellow_state="")
    def change(action:int) -> None:
        clock.current_phase=action
        clock.native_state=greens[action] if action<4 else clock.yellow_state
    def prep(action:int) -> None:
        old=greens[clock._strict_green_action]
        new=greens[action]
        clock.yellow_state="".join("y" if a in "Gg" and b not in "Gg" else a for a,b in zip(old,new))
        change(4)
    clock._change_phase=change
    clock.prep_phase=prep
    agent=FixedTimeAgent.__new__(FixedTimeAgent)
    agent.inter_obj=clock
    agent.t_fixed=30
    actions=clock.current_phase
    result=[]
    for tick in range(int(horizon/.5)):
        if tick%20==0:
            actions=agent.get_action(None,np.array([clock.current_phase]),test=True)
        Intersection._strict_pseudo_step(clock,actions)
        result.append({"offset":(tick+1)*.5,"action":actions,"phase":{"green":clock._strict_green_action,
            "yellow_target":clock._strict_transition_target,"phase_age":clock.current_phase_time,"state":clock.native_state}})
    return result


class LongArrivalSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.greens=["Grrs","rGrs","rrGs","rrrs"]
        self.phase={"green":0,"yellow_target":None,"phase_age":0.,"state":self.greens[0]}

    def test_source_geometry_derives80_not_a_window_scan(self) -> None:
        root=Path(__file__).resolve().parents[1]
        scale=source_horizon(root/"data/raw_data/changsha4x4/changsha4x4.net.xml")
        self.assertEqual(scale["incoming_lanes"],192)
        self.assertEqual(scale["horizon_seconds"],80)
        self.assertAlmostEqual(scale["median_free_seconds"],70.73254139668828)

    def test_actual_native_methods_match_every_source_frame(self) -> None:
        for green in range(4):
            for age in (0.,7.,17.,27.,30.,37.):
                phase={"green":green,"yellow_target":None,"phase_age":age,"state":self.greens[green]}
                with self.subTest(green=green,age=age):
                    self.assertEqual(fixedtime_plan_frames(phase,self.greens),native_reference(phase,self.greens))

    def test_current_hold_has_first_observed_green0(self) -> None:
        first,total=planned_availability(self.phase,self.greens,0)
        self.assertEqual(first,0.)
        self.assertEqual(total,30.)

    def test_current_green_about_to_be_switched_not_false_future_availability(self) -> None:
        phase=dict(self.phase,phase_age=37.)
        first,total=planned_availability(phase,self.greens,0)
        self.assertEqual((first,total),(80.,0.))

    def test_native_three_second_yellow_first_green_sample3_5(self) -> None:
        phase=dict(self.phase,phase_age=37.)
        first,total=planned_availability(phase,self.greens,1)
        self.assertEqual(first,3.5)
        self.assertEqual(total,37.)

    def test_invariant_stop_permission_not_called_protected_G(self) -> None:
        self.assertEqual(planned_availability(self.phase,self.greens,3),(80.,0.))

    def test_initial_yellow_unsupported_not_extrapolated(self) -> None:
        with self.assertRaises(ValueError):
            fixedtime_plan_frames(dict(self.phase,yellow_target=1),self.greens)

    def test_changed_native_yellow_budget_rejected(self) -> None:
        with self.assertRaises(ValueError):
            fixedtime_plan_frames(self.phase,self.greens,yellow=1.)

    def test_missing_label_zero_block_dimension28(self) -> None:
        physical=[0.]*23
        values=long_arrival_inputs(physical,(33.5,37.),None)
        self.assertEqual(len(values),28)
        self.assertEqual(values[23:25],[33.5,37.])
        self.assertEqual(values[-3:],[0.,0.,0.])

    def test_style_only_optional_block(self) -> None:
        physical=[0.]*23
        neutral=long_arrival_inputs(physical,(33.5,37.),None)
        behavior=long_arrival_inputs(physical,(33.5,37.),2)
        self.assertEqual(neutral[:25],behavior[:25])
        self.assertEqual(behavior[-3:],[0.,0.,1.])


if __name__=="__main__":
    unittest.main()
