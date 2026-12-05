"""Read recorded executed signals; distinguish right-censored yellow runs."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/behavior_signal_summary/dbh_h20_single_phase_probe/recovery_v3'

def audit() -> dict:
    result = {}
    for mode in ('capture','control','intervention'):
        rows = [json.loads(s) for s in (OUT/f'{mode}.jsonl').read_text().splitlines()]
        complete, censored = [], []
        for key in rows[0]['state']['signals']:
            length = 0
            for row in rows:
                if 'y' in row['state']['signals'][key]['state'].lower():
                    length += 1
                elif length:
                    complete.append(length*.5)
                    length = 0
            if length:
                censored.append(length*.5)
        result[mode] = dict(complete_count=len(complete), durations=sorted(set(complete)),
                            right_censored=censored, passed=bool(complete) and all(t==3 for t in complete))
    with (OUT/'executed_yellow_audit.json').open('x') as f:
        json.dump(result,f,indent=2)
    return result

if __name__ == '__main__':
    print(json.dumps(audit()))
