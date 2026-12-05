"""Six matched bounded long-arrival predictors, no H35 model reuse."""
from __future__ import annotations

import hashlib
from typing import Any,Mapping,Sequence
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from utils.traffic.source_scaled_long_arrival import long_arrival_inputs

ARMS=("physical","behavior","permutation")


def identity_hash(row:Mapping[str,Any]) -> str:
    return hashlib.sha256(f"{row['seed']}:{row['decision']}:{row['vehicle']}".encode()).hexdigest()


def selected_rows(rows:Sequence[Mapping[str,Any]],limit:int) -> list[Mapping[str,Any]]:
    if limit<100:
        raise ValueError("bounded fitting sample minimum100 required")
    keys=[identity_hash(r) for r in rows]
    if len(set(keys))!=len(keys):
        raise ValueError("duplicate current-cohort fitting identities")
    return [rows[i] for i in sorted(range(len(rows)),key=lambda i:keys[i])[:limit]]


def predictor_inputs(row:Mapping[str,Any],arm:str) -> list[float]:
    if arm not in ARMS:
        raise ValueError("unknown matched arm")
    style=None if arm=="physical" else row["style"] if arm=="behavior" else row["permuted_style"]
    return long_arrival_inputs(row["physical"],row["plan"],style)


class LongArrivalPredictors:
    def __init__(self,settings:Mapping[str,Any],limit:int) -> None:
        self.settings=dict(settings)
        self.limit=int(limit)
        self.models:dict[str,list[Any]]={}
        self.training_receipt:dict[str,Any]={}

    def fit(self,rows:Sequence[Mapping[str,Any]]) -> None:
        if self.models:
            raise RuntimeError("one fit only, no heldout refit")
        chosen=selected_rows(rows,self.limit)
        if len(chosen)<100:
            raise ValueError("insufficient selected fitting data")
        labels=[np.asarray([r[key] for r in chosen],np.float64) for key in ("arrival_event","arrival_restricted_time")]
        if not np.all(np.isin(labels[0],[0,1])) or not np.all((labels[1]>0)&(labels[1]<=80)):
            raise ValueError("finite event/restricted80s labels required")
        self.training_receipt={"rows":len(chosen),"selected_row_keys_sha":hashlib.sha256("\n".join(identity_hash(r) for r in chosen).encode()).hexdigest(),
                              "input_dimensions":28,"horizon_seconds":80,"models_total":6}
        for arm in ARMS:
            inputs=np.asarray([predictor_inputs(r,arm) for r in chosen],np.float64)
            models=[]
            for values in labels:
                model=HistGradientBoostingRegressor(**self.settings)
                model.fit(inputs,values)
                models.append(model)
            self.models[arm]=models

    def predict(self,rows:Sequence[Mapping[str,Any]]) -> dict[str,np.ndarray]:
        if set(self.models)!=set(ARMS):
            raise RuntimeError("complete six-model frozen fit required")
        if not rows:
            return {arm:np.empty((0,2)) for arm in ARMS}
        output={}
        missing=np.asarray([r["style"] is None for r in rows])
        for arm in ARMS:
            inputs=np.asarray([predictor_inputs(r,arm) for r in rows],np.float64)
            predictions=np.column_stack([np.clip(self.models[arm][0].predict(inputs),0.,1.),np.clip(self.models[arm][1].predict(inputs),0.,80.)])
            if arm!="physical":
                predictions[missing]=output["physical"][missing]
            output[arm]=predictions
        return output
