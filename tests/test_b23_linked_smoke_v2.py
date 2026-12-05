from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]


def module():
    path = ROOT / "scripts/run_b23_linked_smoke_v2.py"
    spec = importlib.util.spec_from_file_location("b23_linked", path)
    loaded = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(loaded)
    return loaded


def test_native_names_and_fresh_seed_are_frozen():
    loaded = module()
    assert loaded.SEED == 1203
    assert {key: value[1] for key, value in loaded.METHODS.items()} == {
        "mappo": "mappo", "ma2c": "ma2c", "maddpg": "maddpg"
    }


def test_protocol_records_alias_failure_and_no_ranking():
    loaded = module()
    text = loaded.PROTOCOL.read_text()
    assert "aliases prevented MAPPO, MA2C and MADDPG" in text
    assert "no efficacy ranking" in text

