"""Read-only original-queue discharge collection at exact applied onset."""
import json
from utils.behavior.exact_startup import ExactStartupCollector
from utils.behavior.discharge_cohort import DischargeCohort


class DischargeCollector(ExactStartupCollector):
    def __init__(self, world, directory) -> None:
        super().__init__(world, directory)
        self.cohorts: dict[str, DischargeCohort] = {}
        self.discharge_stream = (directory / 'discharge_cohorts.jsonl').open('x')
        exact_step_sim = world.step_sim

        def observed_step_sim():
            applied = self.snapshot(False)
            for lane, state in applied.items():
                if not self.before_snapshot[lane]['green'] and state['green']:
                    if lane in self.cohorts:
                        raise ValueError('unclosed preceding cohort')
                    cohort = DischargeCohort(self.before_time, lane,
                        self.queued_before[lane], {**self.context_before[lane],
                            'executed_action_id': state['action_id'],
                            'signal_state': state['state'],
                            'intersection_id': state['intersection_id'],
                            'feature_time': self.before_time})
                    if cohort.closed:
                        self.write_cohort(cohort)
                    else:
                        self.cohorts[lane] = cohort
            return exact_step_sim()

        world.step_sim = observed_step_sim

    def before_step(self) -> None:
        super().before_step()
        eng = self.world.eng
        self.queued_before = {}
        self.context_before = {}
        for lane, link in self.links.items():
            vehicles = {}
            for vehicle in eng.lane.getLastStepVehicleIDs(lane):
                speed = float(eng.vehicle.getSpeed(vehicle))
                if speed >= .1:
                    continue
                history = list(self.history.get(vehicle, ()))
                vehicles[vehicle] = dict(speed=speed,
                    position=float(eng.vehicle.getLanePosition(vehicle)),
                    type_oracle=str(eng.vehicle.getTypeID(vehicle)),
                    acceleration=float(eng.vehicle.getAcceleration(vehicle)),
                    history=history, history_available=bool(history),
                    history_scope='partial front-only observations, gaps not interpolated')
            self.queued_before[lane] = vehicles
            self.context_before[lane] = dict(
                lane_count=int(eng.lane.getLastStepVehicleNumber(lane)),
                queue=int(eng.lane.getLastStepHaltingNumber(lane)),
                downstream_occupancy={d: float(eng.lane.getLastStepOccupancy(d))
                                      for d in sorted(link['destinations'])},
                type_scope='SYNTHETIC_NOT_CALIBRATED')

    def write_cohort(self, cohort: DischargeCohort) -> None:
        self.discharge_stream.write(json.dumps(cohort.record(), allow_nan=False) + '\n')

    def after_step(self) -> None:
        super().after_step()
        eng = self.world.eng
        lanes = {v: str(eng.vehicle.getLaneID(v)) for v in eng.vehicle.getIDList()}
        excluded = set(eng.simulation.getStartingTeleportIDList()) | set(eng.simulation.getCollidingVehiclesIDList())
        states = self.snapshot(False)
        for lane, cohort in list(self.cohorts.items()):
            same = states[lane]['green'] and states[lane]['state'] == cohort.features['signal_state']
            cohort.step(self.before_time, self.last_time, lanes,
                        self.links[lane]['destinations'], same, excluded)
            if cohort.closed:
                self.write_cohort(cohort)
                del self.cohorts[lane]

    def close(self) -> None:
        for cohort in self.cohorts.values():
            cohort.close(self.last_time)
            self.write_cohort(cohort)
        self.cohorts.clear()
        self.discharge_stream.close()
        super().close()
