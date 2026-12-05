"""Offline connection-index and downstream-occupancy audit."""
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/behavior_signal_summary/dbh_h20_multi_actions/v1'

def main() -> None:
    net=ET.parse(ROOT/'data/raw_data/changsha4x4/changsha4x4.net.xml').getroot()
    links=[dict(c.attrib) for c in net.findall('connection') if c.get('from')=='-E28' and c.get('fromLane')=='2' and c.get('to')=='E29']
    assert links and all(c.get('tl') for c in links)
    report={'links':links,'modes':{}}
    for mode in ('control','rank5'):
        counts=Counter();samples=[];previous=None
        for line in (OUT/'821'/f'{mode}.jsonl').open():
            s=json.loads(line)['state']
            if not 300<s['time']<578:
                continue
            chars=''.join(s['signals'][c['tl']]['state'][int(c['linkIndex'])] for c in links)
            counts[chars]+=.5
            lanes={c['to']+'_'+c['toLane'] for c in links}
            downstream=[v for v in s['vehicles'].values() if v['lane'] in lanes]
            v=s['vehicles'].get('13.30')
            if chars!=previous or s['time']%30==0:
                samples.append(dict(time=s['time'],signals=chars,vehicle=v,
                    downstream_count=len(downstream),downstream_stopped=sum(x['speed']<.1 for x in downstream),
                    nearest_downstream_position=min((x['position'] for x in downstream),default=None)))
                previous=chars
        report['modes'][mode]=dict(signal_seconds=dict(counts),samples=samples)
    with (OUT/'movement_service_audit.json').open('x') as f:
        json.dump(report,f,indent=2)
    print(json.dumps(dict(links=links,modes={m:dict(signal_seconds=r['signal_seconds'],samples=r['samples']) for m,r in report['modes'].items()})))

if __name__=='__main__':
    main()
