"""Matched proven regressors with explicit missing-label neutral fallback."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from utils.traffic.individual_arrival_release import TARGETS, model_input, row_hash

ARMS = ("physical", "behavior", "permutation")


class IndividualPredictors:
    def __init__(self, settings: Mapping[str, Any], row_limit: int) -> None:
        self.settings = dict(settings)
        self.row_limit = int(row_limit)
        self.models: dict[str, list[list[Any]]] = {}
        self.training_receipts: list[dict[str, Any]] = []

    def fit(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if self.models:
            raise RuntimeError("registered model may be fitted only once")
        self.models = {arm: [] for arm in ARMS}
        for target, name in enumerate(TARGETS):
            indices = sorted((i for i,row in enumerate(rows) if row["eligible"][target]), key=lambda i: row_hash(rows[i]))[:self.row_limit]
            if len(indices) < 100:
                raise ValueError("INSUFFICIENT_TRAINING_TARGET:" + name)
            chosen = [rows[i] for i in indices]
            labels = [np.asarray([row[key][target] for row in chosen], np.float64) for key in ("event","restricted_time")]
            keys = [row_hash(row) for row in chosen]
            import hashlib
            self.training_receipts.append({"target":name,"rows":len(indices),"selected_row_keys_sha":hashlib.sha256("\n".join(keys).encode()).hexdigest()})
            for arm in ARMS:
                inputs = np.asarray([model_input(row,arm) for row in chosen], np.float64)
                models = []
                for label in labels:
                    model = HistGradientBoostingRegressor(**self.settings)
                    model.fit(inputs,label)
                    models.append(model)
                self.models[arm].append(models)

    def predict(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        if not self.models:
            raise RuntimeError("registered predictors not fitted")
        if not rows:
            return {arm:np.empty((0,3,2)) for arm in ARMS}
        outputs = {}
        for arm in ARMS:
            inputs = np.asarray([model_input(row,arm) for row in rows], np.float64)
            result = np.empty((len(rows),3,2))
            for target, models in enumerate(self.models[arm]):
                result[:,target,0] = np.clip(models[0].predict(inputs),0.,1.)
                result[:,target,1] = np.clip(models[1].predict(inputs),0.,10.)
            if arm != "physical":
                missing = np.asarray([row["style"] is None for row in rows])
                result[missing] = outputs["physical"][missing]
            outputs[arm] = result
        return outputs
