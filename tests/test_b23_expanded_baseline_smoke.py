from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_b23_expanded_baseline_smoke.py"


def load_module():
    spec = importlib.util.spec_from_file_location("b23_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_candidate_set_and_fresh_seed_are_frozen():
    module = load_module()
    assert tuple(module.METHODS) == ("mappo", "ma2c", "maddpg")
    assert module.SEED == 1201


def test_sources_exist_and_are_native_configs():
    module = load_module()
    for source, registry_name in module.METHODS.values():
        assert (ROOT / source).is_file()
        assert registry_name in {"mappo", "ma2c", "maddpg"}


def test_protocol_forbids_ranking_and_route_control():
    text = (ROOT / "experiments/b23-expanded-baselines/protocol_compatibility_smoke_v1.md").read_text()
    assert "does not authorize efficacy ranking" in text
    assert "Fixed OD, departure times and route paths" in text
    assert "signal phases are the only actions" in text

