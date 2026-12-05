"""Driving-behaviour heterogeneity: class definitions, compositions and scenario routes.

The three human classes follow the profiles shipped with the original emergency-vehicle
project (``behavior_vehicle_profiles.json``), which are explicitly *controlled sensitivity
profiles* rather than trajectory-calibrated parameters.  The empirical composition
(72.5 % calm / 6.2 % neutral / 21.2 % aggressive) comes from the IVIS+HDBSCAN
classification of 4.52 M Changsha trips.

The automated-vehicle (AV) profile is defined separately: deterministic car following
(sigma = 0), short time headway and smooth acceleration, i.e. an ACC/CACC-like
controller.  It is deliberately *not* a copy of the calm human profile.
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import PROJECT_ROOT, project_path

CLASSES = ["calm", "neutral", "aggressive", "av"]

#: SUMO vType attributes.  ``emissionClass`` is identical for every class so that the
#: comparison isolates driving behaviour from powertrain differences (all vehicles are
#: conventional petrol cars, Euro-4).
PROFILES: Dict[str, Dict[str, str]] = {
    "calm": dict(
        id="behavior_calm", vClass="passenger", accel="1.8", decel="3.5",
        emergencyDecel="6.0", tau="1.4", minGap="2.8", sigma="0.25",
        speedFactor="normc(0.92,0.04,0.70,1.10)", length="5.0", maxSpeed="25.0",
        color="0.35,0.65,1.00", emissionClass="PHEMlight5/PC_EU4_G",
    ),
    "neutral": dict(
        id="behavior_neutral", vClass="passenger", accel="2.4", decel="4.5",
        emergencyDecel="6.5", tau="1.0", minGap="2.5", sigma="0.50",
        speedFactor="normc(1.00,0.05,0.80,1.20)", length="5.0", maxSpeed="25.0",
        color="0.45,0.45,0.45", emissionClass="PHEMlight5/PC_EU4_G",
    ),
    "aggressive": dict(
        id="behavior_aggressive", vClass="passenger", accel="3.0", decel="5.0",
        emergencyDecel="7.0", tau="0.8", minGap="2.0", sigma="0.75",
        speedFactor="normc(1.08,0.06,0.90,1.30)", length="5.0", maxSpeed="25.0",
        color="1.00,0.45,0.25", emissionClass="PHEMlight5/PC_EU4_G",
    ),
    "av": dict(
        id="behavior_av", vClass="passenger", accel="2.6", decel="4.2",
        emergencyDecel="7.0", tau="0.9", minGap="2.0", sigma="0.00",
        speedFactor="normc(1.00,0.01,0.97,1.03)", length="5.0", maxSpeed="25.0",
        color="0.10,0.55,0.35", emissionClass="PHEMlight5/PC_EU4_G",
        laneChangeModel="LC2013", lcSpeedGain="1.2", lcCooperative="1.0",
    ),
}


@dataclass
class Composition:
    p_av: float
    agg_share_hdv: float
    calm_share_hdv: float = 0.9212      # 0.7254 / (0.7254 + 0.0621)
    neutral_share_hdv: float = 0.0788

    def shares(self) -> Dict[str, float]:
        """Class shares over the whole fleet.

        ``agg_share_hdv`` is the share of *human-driven* vehicles that are
        aggressive; the remaining HDVs are split between calm and neutral in the
        empirical ratio ``calm_share_hdv : neutral_share_hdv``.  Scaling by
        ``(1 - agg_share_hdv)`` keeps the four shares on the simplex for any
        value of ``agg_share_hdv`` (an earlier version added the raw ratio to
        the aggressive share and produced negative neutral shares whenever
        ``calm_share_hdv + agg_share_hdv > 1``).
        """
        hdv = 1.0 - self.p_av
        rest = max(1.0 - self.agg_share_hdv, 0.0)
        return {
            "calm": hdv * rest * self.calm_share_hdv,
            "neutral": hdv * rest * self.neutral_share_hdv,
            "aggressive": hdv * self.agg_share_hdv,
            "av": self.p_av,
        }

    def as_array(self) -> np.ndarray:
        s = self.shares()
        return np.array([s[c] for c in CLASSES], dtype=np.float64)


def load_empirical_composition() -> Dict[str, object]:
    path = project_path("data", "processed", "behavior_composition_full.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    path = project_path("data", "processed", "behavior_composition.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def empirical_hdv_split() -> tuple:
    comp = load_empirical_composition()
    sh = comp["trip_weighted_shares"]
    denom = sh["calm_share"] + sh["neutral_share"]
    return sh["calm_share"] / denom, sh["neutral_share"] / denom


def assign_classes(n: int, comp: Composition, rng: np.random.Generator) -> np.ndarray:
    """Stratified assignment with exact class counts (reproducible)."""
    shares = comp.shares()
    counts = {c: int(round(n * shares[c])) for c in CLASSES}
    diff = n - sum(counts.values())
    counts["calm"] += diff
    labels: List[str] = []
    for c in CLASSES:
        labels.extend([c] * max(counts[c], 0))
    labels = labels[:n]
    rng.shuffle(labels)
    return np.asarray(labels)


def _vtype_xml(parent: ET.Element, cls: str, index: int) -> None:
    attrs = dict(PROFILES[cls])
    et = ET.Element("vType")
    for k, v in attrs.items():
        et.set(k, v)
    parent.insert(index, et)


def build_route_file(src: str, dst: str, comp: Composition, seed: int,
                     depart_scale: float = 1.0, max_depart: Optional[float] = None) -> Dict[str, object]:
    """Rewrite a SUMO route file with per-vehicle behaviour classes.

    ``depart_scale`` < 1 stretches the departure process (lower demand intensity),
    > 1 compresses it (higher intensity).  The OD matrix and the vehicle count are kept
    unchanged, so demand composition is identical across methods.
    """
    tree = ET.parse(src)
    root = tree.getroot()
    vehicles = root.findall("vehicle")
    n = len(vehicles)
    rng = np.random.default_rng(seed)
    labels = assign_classes(n, comp, rng)

    # strip pre-existing vTypes and rebuild the ordered class definitions
    for vt in list(root.findall("vType")):
        root.remove(vt)
    for i, c in enumerate(CLASSES):
        _vtype_xml(root, c, i)

    counts = {c: int((labels == c).sum()) for c in CLASSES}
    for veh, lab in zip(vehicles, labels):
        veh.set("type", PROFILES[lab]["id"])
        veh.attrib.pop("type_dist", None)
        d = float(veh.get("depart"))
        nd = d / depart_scale
        if max_depart is not None:
            nd = min(nd, max_depart)
        veh.set("depart", f"{nd:.2f}")

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tree.write(dst, encoding="UTF-8", xml_declaration=True)
    return {
        "route_file": dst,
        "n_vehicles": n,
        "class_counts": counts,
        "class_shares": {c: counts[c] / max(n, 1) for c in CLASSES},
        "p_av": comp.p_av,
        "agg_share_hdv": comp.agg_share_hdv,
        "depart_scale": depart_scale,
        "seed": seed,
        "profile_source": "controlled_profiles_plus_literature_AV",
    }
