"""Action-specific linear design; no global behavior offset masquerading as ranking."""
from utils.behavior.action_value_features import build_features


def build_action_design(record: dict, candidate: int, use_history: bool) -> list[float]:
    raw = build_features(record, candidate, use_history)
    # Remove candidate onehot; each action receives its own intercept and state block.
    state = [1.0] + raw[:20] + raw[24:]
    return [value if action == candidate else 0.0
            for action in range(4) for value in state]
