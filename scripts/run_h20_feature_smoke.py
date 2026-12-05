"""Seed830 pre-action feature collection smoke, two feedback branches."""
from pathlib import Path
from collections import deque
import hashlib
import json
import math
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_h20_closed_loop as feedback
from utils.behavior.action_value_features import build_features
base=feedback.base
base.OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_action_value/feature_smoke_v1'
base.SEEDS=(830,)
base.name=lambda seed: f'changsha4x4_h20_feature_seed{seed}'
base.__file__=__file__
feedback.__file__=__file__
original_child=base.child
original_digest=feedback.original_digest

def digest(path: Path) -> str:
    if Path(path).resolve()==Path(__file__).resolve():
        return hashlib.sha256(b''.join(p.read_bytes() for p in (
            Path(__file__),ROOT/'scripts/run_h20_multi_actions.py',ROOT/'scripts/run_h20_closed_loop.py',
            ROOT/'experiments/h20-service-dynamics/protocol_action_value_dataset_v1.md'))).hexdigest()
    return original_digest(path)

base.digest=digest

def child(seed: int, mode: str) -> None:
    from world.world_sumo import World
    original=World.step
    history=deque()
    def collect(world, action=None):
        t=float(world.eng.simulation.getTime())
        target=sorted(world.intersections,key=lambda i:i.id)[5]
        links=world.eng.trafficlight.getControlledLinks(target.id)
        incoming={c[0] for group in links for c in group}
        ids={v for lane in incoming for v in world.eng.lane.getLastStepVehicleIDs(lane)}
        for v in sorted(ids):
            history.append((t,v,float(world.eng.vehicle.getAcceleration(v))))
        while history and history[0][0]<t-10:
            history.popleft()
        if t==300:
            traffic=[]
            assert len(target.green_phases)==4
            for phase in target.green_phases:
                selected=[c for index,group in enumerate(links) if phase.state[index] in 'Gg' for c in group]
                lanes={c[0] for c in selected};out={c[1] for c in selected}
                vehicles={v for lane in lanes for v in world.eng.lane.getLastStepVehicleIDs(lane)}
                speeds=[float(world.eng.vehicle.getSpeed(v)) for v in sorted(vehicles)]
                traffic.append(dict(queue=sum(s<.1 for s in speeds),count=len(speeds),
                    mean_speed=sum(speeds)/len(speeds) if speeds else 0.,
                    downstream_count=len({v for lane in out for v in world.eng.lane.getLastStepVehicleIDs(lane)})))
            samples=[r for r in history if r[1] in ids]
            values=[r[2] for r in samples];mean=sum(values)/len(values) if values else 0.
            h=dict(available_fraction=len({r[1] for r in samples})/len(ids) if ids else 0.,
                   sample_count=len(samples),span=t-min((r[0] for r in samples),default=t),
                   accel_mean=mean,accel_std=math.sqrt(sum((v-mean)**2 for v in values)/len(values)) if values else 0.,
                   deceleration_share=sum(v<-.5 for v in values)/len(values) if values else 0.)
            record=dict(decision_time=t,traffic_timestamp=t,history_timestamp=max((r[0] for r in samples),default=t),
                        current_phase=target._strict_green_action,phase_traffic=traffic,history=h,
                        target=target.id,history_samples=samples,scope='synthetic simulator trajectory history; not calibrated observed coverage')
            feature={str(a):dict(traffic=build_features(record,a,False),history=build_features(record,a,True)) for a in range(4)}
            base.save(base.OUT/str(seed)/f'{mode}_pre_action.json',dict(record=record,features=feature))
        return original(world,action)
    World.step=collect
    original_child(seed,mode)

base.child=child
if __name__=='__main__':
    base.main()
