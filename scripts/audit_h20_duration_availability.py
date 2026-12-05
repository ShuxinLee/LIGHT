"""Audit conversion coverage; pilot data never used for predictive fitting."""
from pathlib import Path
import sys
import json
import hashlib
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.behavior.discharge_duration import duration_label
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_discharge/measurement_v1'

def main() -> None:
    reg=json.loads((OUT.parent/'measurement_v1_registration.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in reg['hashes'].items())
    counts=Counter()
    for r in map(json.loads,(OUT/'discharge_cohorts.jsonl').read_text().splitlines()):
        label=duration_label(r)
        counts[label['status']]+=1
        if label['status']=='OK':
            counts[label['reason']]+=1
    result=dict(counts=dict(counts), frozen_schema_hashes_match=True,
                all_multi_convertible=counts['UNAVAILABLE_EARLIEST_CENSOR_TIME']==0,
                scope='Pilot label availability only; no fitting or control inference.')
    with (OUT/'duration_availability_audit.json').open('x') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
