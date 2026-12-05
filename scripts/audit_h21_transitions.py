"""Reconcile existing trace against full snapshots without launching SUMO."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def classify(old: str, new: str | None, edges: dict, links: dict) -> tuple[str, tuple | None]:
    if new is None:
        return 'disappeared', None
    if old == new:
        return 'stayed', None
    matches = {m for m in links[old] if new == m[2] or (m[3] and new == m[3])}
    if len(matches) == 1:
        return 'confirmed', next(iter(matches))
    if matches:
        return 'ambiguous', None
    if old in edges and new in edges and edges[old] == edges[new]:
        return 'same_edge_lane_change', None
    return 'unresolved', None


def topology(path: Path) -> tuple[dict, dict]:
    root = ET.parse(path).getroot()
    lanes, edges = {}, {}
    for edge in root.findall('edge'):
        for lane in edge.findall('lane'):
            lanes[(edge.attrib['id'], lane.attrib['index'])] = lane.attrib['id']
            edges[lane.attrib['id']] = edge.attrib['id']
    links = {}
    for c in root.findall('connection'):
        a = c.attrib
        if 'tl' not in a:
            continue
        incoming = lanes[(a['from'], a['fromLane'])]
        outgoing = lanes[(a['to'], a['toLane'])]
        links.setdefault(incoming, set()).add((a['tl'], int(a['linkIndex']), outgoing, a.get('via', '')))
    return edges, links


def audit(directory: Path, edges: dict, links: dict) -> dict:
    expected = Counter()
    first_crossings = 0
    with (directory/'movement_trace.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['start'] < .5:
                first_crossings += 1
                continue
            expected[(r['vehicle'], r['start'], r['end'], r['incoming'], r['observed_destination'],
                      r['intersection'], r['link_index'])] += 1
    actual, counts, green, intersection_counts = Counter(), Counter(), Counter(), Counter()
    previous, rows, valid_times, clean, first_empty = None, 0, True, True, False
    with (directory/'capture.jsonl').open() as stream:
        for line in stream:
            state = json.loads(line)['state']
            rows += 1
            clean &= not state['collision'] and not state['teleport']
            if previous is None:
                first_empty = not state['vehicles'] and state['time'] == .5
                previous = state
                continue
            valid_times &= state['time']-previous['time'] == .5
            for v, before in previous['vehicles'].items():
                old = before['lane']
                if old not in links:
                    continue
                after = state['vehicles'].get(v)
                new = after['lane'] if after else None
                category, movement = classify(old, new, edges, links)
                counts[category] += 1
                if movement is not None:
                    inter, index, _, _ = movement
                    actual[(v, previous['time'], state['time'], old, new, inter, index)] += 1
                    intersection_counts[inter] += 1
                    both = (previous['signals'][inter]['state'][index] in 'Gg'
                            and state['signals'][inter]['state'][index] in 'Gg')
                    green['both_endpoints_green' if both else 'other_signal_exposure'] += 1
            previous = state
    observer = json.loads((directory/'trace_audit.json').read_text())
    checks = dict(snapshot_count=rows == 1200, time_step=bool(valid_times), clean=bool(clean),
                  initial_scope=first_empty and first_crossings == 0,
                  crossing_multiset=actual == expected,
                  total_crossings=counts['confirmed'] == observer['counts'].get('confirmed', 0),
                  stayed=counts['stayed'] == observer['counts'].get('stayed', 0),
                  unknown_reconciliation=counts['same_edge_lane_change']+counts['unresolved'] ==
                      observer['counts'].get('lane_change_or_unknown', 0),
                  no_unresolved=all(counts[c] == 0 for c in ('unresolved', 'ambiguous', 'disappeared')))
    return dict(checks=checks, passed=all(checks.values()), counts=dict(counts),
                signal_exposure=dict(green), intersections=dict(intersection_counts),
                missing_crossings=[list(k) for k in (expected-actual)][:20],
                extra_crossings=[list(k) for k in (actual-expected)][:20],
                saturation_labels_authorized=False,
                limitation='Endpoint exposure is not latent service capacity or continuous demand/receiving availability')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--network', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    edges, links = topology(args.network)
    results = {str(seed): audit(args.source/str(seed), edges, links) for seed in (904, 905)}
    files = [args.network, Path(__file__), ROOT/'experiments/h21-network-service-control/protocol_transition_audit_v1.md']
    files += [args.source/str(s)/f for s in (904, 905) for f in ('capture.jsonl', 'movement_trace.jsonl', 'trace_audit.json')]
    hashes = {}
    for path in files:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                h.update(block)
        hashes[str(path)] = h.hexdigest()
    result = dict(passed=all(r['passed'] for r in results.values()), seeds=results,
                  seconds=time.monotonic()-started, source_hashes=hashes, simulation_runs=0, model_fits=0)
    (args.output/'decision.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'source_hashes'}))


if __name__ == '__main__':
    main()
