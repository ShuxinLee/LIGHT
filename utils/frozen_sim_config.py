"""Validate frozen simulator metadata before any configuration write."""
from __future__ import annotations
from pathlib import Path
import xml.etree.ElementTree as ET


def validate_frozen_config(original: dict, resolved: dict, root: Path) -> None:
    changed = sorted(k for k in original.keys() | resolved.keys()
                     if original.get(k) != resolved.get(k))
    if changed:
        raise ValueError(f'Frozen simulator config conflict: {changed}')
    runtime = Path(original['combined_file'])
    if not runtime.is_absolute():
        runtime = root / original['dir'] / runtime
    xml = ET.parse(runtime).getroot()
    for tag, key in (('random_number/seed', 'seed'), ('time/step-length', 'interval'),
                     ('processing/scale', 'scale')):
        node = xml.find(tag)
        if node is None or float(node.attrib['value']) != float(original[key]):
            raise ValueError(f'Frozen runtime mismatch: {key}')
    for tag, key in (('input/net-file', 'roadnetFile'), ('input/route-files', 'flowFile')):
        node = xml.find(tag)
        if node is None:
            raise ValueError(f'Missing runtime dependency: {tag}')
        actual = (runtime.parent / node.attrib['value']).resolve()
        expected = (root / original['dir'] / original[key]).resolve()
        if actual != expected or not actual.is_file():
            raise ValueError(f'Frozen runtime dependency mismatch: {key}')
