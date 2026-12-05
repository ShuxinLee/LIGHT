"""Retain every paired result; unsafe runs are not efficacy evidence."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_multi_actions/v1'

def main() -> None:
    batch=json.loads((OUT/'decision.json').read_text())
    results,events=[],[]
    for result in batch['seeds']:
        seed=result['seed']
        if 'error' in result:
            raise RuntimeError('Incomplete seed; preserve failure before summarizing')
        base=result['costs']['control']
        for mode,check in result['checks'].items():
            if not check['clean']:
                for line in (OUT/str(seed)/f'{mode}.jsonl').open():
                    state=json.loads(line)['state']
                    if state['collision'] or state['teleport']:
                        events.append(dict(seed=seed,mode=mode,time=state['time'],collision=state['collision'],teleport=state['teleport']))
            if mode.startswith('rank'):
                cost=result['costs'][mode]
                results.append(dict(seed=seed,location=mode,integrity_pass=all(check.values()) and result['hashes_unchanged'],
                    control_queue=base['queue_vehicle_seconds'],intervention_queue=cost['queue_vehicle_seconds'],
                    queue_difference=cost['queue_vehicle_seconds']-base['queue_vehicle_seconds'],
                    control_lane_speed_loss=base['lane_speed_loss'],intervention_lane_speed_loss=cost['lane_speed_loss'],
                    speed_loss_difference=cost['lane_speed_loss']-base['lane_speed_loss']))
    with (OUT/'paired_diagnostic_costs.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    with (OUT/'physical_event_audit.json').open('x') as f:
        json.dump(events,f,indent=2)
    summary=dict(pairs=len(results),valid_pairs=sum(r['integrity_pass'] for r in results),
                 physical_event_steps=len(events),events=events,gate_pass=batch['passed'])
    with (OUT/'summary_audit.json').open('x') as f:
        json.dump(summary,f,indent=2)
    print(json.dumps(summary))

if __name__=='__main__':
    main()
