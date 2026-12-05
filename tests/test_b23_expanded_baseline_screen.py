from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]


def module():
    path = ROOT / "scripts/run_b23_expanded_baseline_screen.py"
    spec = importlib.util.spec_from_file_location("b23_screen", path)
    loaded = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(loaded)
    return loaded


def test_frozen_matrix():
    loaded = module()
    assert tuple(loaded.METHODS) == ("ppo", "mappo", "ma2c", "maddpg")
    assert loaded.SEEDS == (1211, 1212, 1213)
    assert len(loaded.METHODS) * len(loaded.SEEDS) == 12


def test_protocol_has_matched_budget_and_gate():
    loaded = module()
    text = loaded.PROTOCOL.read_text()
    assert "7200 world steps" in text
    assert "lower mean queue and lower mean dimensionless delay than PPO" in text
    assert "10% target is not an optimization constraint" in text

