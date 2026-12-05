"""Offline trace comparison; no simulation or inferred SUMO reason codes."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_multi_actions/v1'

def main() -> None:
    result={}
    for mode in ('control','rank5'):
        trace=[]
        segments=[]
        previous=None
        stopped=0.
        maximum=0.
        for line in (OUT/'821'/f'{mode}.jsonl').open():
            r=json.loads(line);s=r['state'];v=s['vehicles'].get('13.30')
            stopped=stopped+.5 if v and v['speed']<.1 else 0.
            maximum=max(maximum,stopped)
            lane=v['lane'] if v else None
            if lane!=previous:
                segments.append(dict(time=s['time'],lane=lane,position=v['position'] if v else None))
                previous=lane
            if v and (s['time']%10==0 or 575<=s['time']<=579):
                trace.append(dict(time=s['time'],**v,consecutive_stopped_seconds=stopped))
        result[mode]=dict(lane_changes=segments,max_consecutive_stopped_seconds=maximum,trace=trace)
    path=OUT/'teleport_vehicle_trace_audit.json'
    with path.open('x') as f:
        json.dump(result,f,indent=2)
    print(json.dumps({m:dict(lane_changes=r['lane_changes'],max_consecutive_stopped_seconds=r['max_consecutive_stopped_seconds'],last_samples=r['trace'][-4:]) for m,r in result.items()}))

if __name__=='__main__':
    main()
