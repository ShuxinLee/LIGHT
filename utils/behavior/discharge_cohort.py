"""Identity-preserving green-discharge bookkeeping, without simulator calls."""
from copy import deepcopy


class DischargeCohort:
    def __init__(self, onset: float, lane: str, vehicles: dict, features: dict,
                 horizon: float = 10.) -> None:
        if horizon <= 0:
            raise ValueError('positive horizon required')
        self.onset = onset
        self.lane = lane
        self.horizon = horizon
        self.vehicles = deepcopy(vehicles)
        self.features = deepcopy(features)
        self.pending = set(vehicles)
        self.crossed: dict[str, list[float]] = {}
        self.censored: dict[str, str] = {}
        self.end = onset
        self.closed = not bool(vehicles)
        self.reason = 'EMPTY' if self.closed else None

    def step(self, start: float, end: float, lanes: dict[str, str],
             destinations: set[str], same_green: bool, excluded: set[str]) -> None:
        if self.closed:
            return
        if start != self.end or end <= start or end > self.onset + self.horizon:
            raise ValueError('invalid cohort interval')
        for vehicle in sorted(self.pending):
            destination = lanes.get(vehicle)
            reason = None
            if vehicle in excluded:
                reason = 'PHYSICAL_CENSOR'
            elif not same_green:
                reason = 'PHASE_CENSOR'
            elif destination is None:
                reason = 'DISAPPEARANCE_CENSOR'
            elif destination in destinations:
                self.crossed[vehicle] = [start, end]
            elif destination != self.lane:
                reason = 'LANE_CHANGE_CENSOR'
            else:
                continue
            if reason:
                self.censored[vehicle] = reason
            self.pending.remove(vehicle)
        self.end = end if same_green else start
        if not self.pending or not same_green or end == self.onset + self.horizon:
            self.closed = True
            self.reason = 'ALL_RESOLVED' if not self.pending else 'HORIZON'

    def close(self, time: float) -> None:
        if not self.closed:
            if time != self.end:
                raise ValueError('cannot certify unobserved exposure')
            self.end = time
            self.closed = True
            self.reason = 'TRAJECTORY_END'

    def record(self) -> dict:
        complete = len(self.crossed) == len(self.vehicles) and bool(self.vehicles)
        eligible = self.closed and bool(self.vehicles) and not self.censored and (
            complete or self.end == self.onset + self.horizon)
        return dict(onset=self.onset, incoming_lane=self.lane, cohort=self.vehicles,
            features=self.features, crossings=self.crossed.copy(), censors=self.censored.copy(),
            unresolved=sorted(self.pending), observed_until=self.end, termination=self.reason,
            count=len(self.crossed), eligible_fixed_horizon=eligible,
            fixed_horizon_count=len(self.crossed) if eligible else None)
