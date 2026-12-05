"""Explicit independent H35 source arithmetic and API boundary checks."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def review(output: Path) -> None:
    from tests.test_individual_arrival_release import fixture
    from utils.traffic.individual_arrival_release import current_rows, PHYSICAL_FEATURES, model_input, permuted_styles
    raw, layout, nodes, greens, cfg = fixture()
    checks = []
    for distance in (10., 30., 100., 201.):
        for speed in (0., .05, 5., 12.):
            for action in range(4):
                raw["lanes"]["e0_0"]["length"] = 300.
                raw["vehicles"]["a"].update(position=300. - distance, speed=speed, acceleration=.7)
                rows = current_rows(raw, layout, nodes, greens, [action] * 16, cfg, 35199, 0)
                checks.append(len(rows) == int(distance <= 200.))
                if not rows:
                    continue
                row = rows[0]
                reference = [distance,speed,.7,10.,200.,10.,0.,0.,0.,0.,float(speed < .1),20.,3. if action else 0.,
                    0.,1.,0.,0.,0.,*[float(char == greens['J0'][action]) for char in 'rGgs'],float(action != 0)]
                checks += [abs(a-b) < 1e-12 for a,b in zip(row["physical"], reference)]
                checks.append(row["eligible"] == [distance > 20., True, speed < .1])
                for style in (None,0,1,2):
                    modified = dict(row, style=style, permuted_style=style)
                    values = model_input(modified, "behavior")
                    checks.append(values[:23] == reference)
                    checks.append(values[23:] == [float(style == k) if style is not None else 0. for k in range(3)])
    forbidden = {"setRoute","setRouteID","changeTarget","rerouteTraveltime","setSpeed","setAcceleration","saveState","loadState"}
    source = ROOT / "utils/traffic/individual_arrival_release.py"
    calls = [n.func.attr for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    checks.append(not forbidden.intersection(calls))
    checks.append(len(PHYSICAL_FEATURES) == 23)
    report = {"status":"PASS" if all(checks) else "FAIL","checks_passed":sum(checks),"checks_failed":sum(not c for c in checks),
        "traffic_ticks":0,"control_gain_established":False}
    with (output / "source_independent_review.json").open("x") as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps(report))
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    review(Path(sys.argv[1]))
