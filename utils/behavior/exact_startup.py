"""Exact applied-green timestamps with unchanged simulation progression."""
from copy import deepcopy
from utils.behavior.startup_events import StartupTracker
from utils.behavior.startup_collector import StartupCollector


class ExactStartupTracker(StartupTracker):
    def applied(self, time: float, before: dict, after: dict) -> list[dict]:
        completed = []
        for lane, new in after.items():
            old = before[lane]
            if old['green'] or not new['green']:
                continue
            if lane in self.pending:
                raise ValueError('uncensored preceding onset')
            row = dict(incoming_lane=lane, intersection_id=new['intersection_id'],
                executed_action_id=new['action_id'], signal_state=new['state'],
                green_onset_interval=[time, time], exact_green_onset=time,
                pre_onset_feature_time=time, pre_onset_features=deepcopy(old['features']),
                vehicle=old['front'], initially_queued=old['queued'],
                empty_at_onset=old['front'] is None, event=False, observation_end=time)
            if old['front'] is None:
                row.update(termination='EMPTY_NOT_ZERO_LATENCY', latency_interval=None)
                completed.append(row)
            else:
                self.pending[lane] = row
        return completed


class ExactStartupCollector(StartupCollector):
    def __init__(self, world, directory) -> None:
        super().__init__(world, directory)
        self.tracker = ExactStartupTracker(10.)
        self.original_step_sim = world.step_sim
        self.applied_calls = 0

        def measured_step_sim():
            now = float(world.eng.simulation.getTime())
            if now != self.before_time:
                raise ValueError('simulation advanced before onset capture')
            applied = self.snapshot(False)
            self.emit(self.tracker.applied(now, self.before_snapshot, applied))
            # Prevent the interval tracker from detecting the same onset again.
            self.before_snapshot = applied
            self.applied_calls += 1
            return self.original_step_sim()

        world.step_sim = measured_step_sim

    def close(self) -> None:
        self.world.step_sim = self.original_step_sim
        super().close()
