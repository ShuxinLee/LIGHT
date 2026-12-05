"""Read-only replay snapshots and strict structural comparison."""
import math

def snapshot(world) -> dict:
    eng=world.eng
    return dict(time=float(eng.simulation.getTime()),
        vehicles={str(v):dict(lane=str(eng.vehicle.getLaneID(v)),
            position=float(eng.vehicle.getLanePosition(v)),speed=float(eng.vehicle.getSpeed(v)),
            route=list(eng.vehicle.getRoute(v))) for v in sorted(eng.vehicle.getIDList())},
        signals={i.id:dict(state=eng.trafficlight.getRedYellowGreenState(i.id),
            target=i._strict_transition_target,elapsed=float(i._strict_transition_elapsed),
            green=i._strict_green_action,phase_time=float(i.current_phase_time))
            for i in world.intersections},
        departed=sorted(eng.simulation.getDepartedIDList()),
        arrived=sorted(eng.simulation.getArrivedIDList()),
        collision=sorted(eng.simulation.getCollidingVehiclesIDList()),
        teleport=sorted(eng.simulation.getStartingTeleportIDList()))

def first_mismatch(left, right, path: str = '$', tolerance: float = 1e-9) -> str | None:
    if type(left) is not type(right):
        return path+':type'
    if isinstance(left,dict):
        if left.keys()!=right.keys(): return path+':keys'
        for key in sorted(left):
            error=first_mismatch(left[key],right[key],path+'.'+str(key),tolerance)
            if error: return error
        return None
    if isinstance(left,list):
        if len(left)!=len(right): return path+':length'
        for i,(a,b) in enumerate(zip(left,right)):
            error=first_mismatch(a,b,f'{path}[{i}]',tolerance)
            if error: return error
        return None
    if isinstance(left,float):
        return None if math.isfinite(left) and math.isfinite(right) and abs(left-right)<=tolerance else path+':numeric'
    return None if left==right else path+':value'
