from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "scripts/run_b23_trained_safety_diagnostic.py"
    spec = importlib.util.spec_from_file_location("b23_safety", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frozen_methods_budget_and_seed():
    module = load_module()
    assert tuple(module.METHODS) == ("ppo", "mappo", "ma2c", "maddpg")
    assert module.SEED == 1202
    text = module.PROTOCOL.read_text()
    assert "10 training episodes" in text
    assert "does not authorize efficacy ranking" in text


def test_all_source_configs_exist():
    module = load_module()
    for source, _ in module.METHODS.values():
        assert (ROOT / source).is_file()

