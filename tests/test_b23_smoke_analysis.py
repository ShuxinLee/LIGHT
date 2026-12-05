from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "scripts/analyze_b23_expanded_baseline_smoke.py"
    spec = importlib.util.spec_from_file_location("b23_analysis", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_analysis_uses_expected_candidates():
    module = load_module()
    assert module.METHODS == ("mappo", "ma2c", "maddpg")


def test_final_test_teleports_are_read_from_step_logs():
    module = load_module()
    assert module.final_test_teleports("mappo") == 44
    assert module.final_test_teleports("ma2c") == 45
    assert module.final_test_teleports("maddpg") == 54

