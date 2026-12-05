"""Behavior heterogeneity helpers.

Imports are kept lazy so baseline signal-control agents do not import pandas
unless behavior data access is explicitly used.
"""

__all__ = [
    "BehaviorLoader",
    "BehaviorProvider",
    "IntersectionGridMapping",
    "append_behavior_features_to_observation",
    "apply_behavior_reward",
    "apply_behavior_reward_for_intersection",
    "compute_behavior_risk_weight",
]


def __getattr__(name):
    if name == "BehaviorLoader":
        from .behavior_loader import BehaviorLoader

        return BehaviorLoader
    if name == "BehaviorProvider":
        from .behavior_provider import BehaviorProvider

        return BehaviorProvider
    if name == "IntersectionGridMapping":
        from .intersection_mapping import IntersectionGridMapping

        return IntersectionGridMapping
    if name == "append_behavior_features_to_observation":
        from .observation import append_behavior_features_to_observation

        return append_behavior_features_to_observation
    if name == "apply_behavior_reward":
        from .reward import apply_behavior_reward

        return apply_behavior_reward
    if name == "apply_behavior_reward_for_intersection":
        from .reward import apply_behavior_reward_for_intersection

        return apply_behavior_reward_for_intersection
    if name == "compute_behavior_risk_weight":
        from .reward import compute_behavior_risk_weight

        return compute_behavior_risk_weight
    raise AttributeError(name)
