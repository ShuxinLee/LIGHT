"""Scalar-safe independent audit recurrence; frozen learner/recording unchanged."""

from __future__ import annotations

import numpy as np


def explicit_targets(signals: np.ndarray, values: np.ndarray, nxt: np.ndarray,
                     terminal: list[bool], reset: list[bool]) -> tuple[np.ndarray,np.ndarray]:
    if signals.shape!=values.shape or signals.shape!=nxt.shape or len(signals)!=len(reset):
        raise ValueError("target dimensions differ")
    advantages=np.zeros_like(signals,dtype=np.float64)
    future=np.zeros_like(signals[0],dtype=np.float64)
    for t in range(len(signals)-1,-1,-1):
        if reset[t]: future=np.zeros_like(future,dtype=np.float64)
        delta=signals[t]+.99*(not terminal[t])*nxt[t]-values[t]
        future=delta+.99*.95*(not terminal[t])*future
        advantages[t]=future
    return advantages,advantages+values
