"""Import numpy first, then run the SAME registered dtype-recovery assertions."""

from __future__ import annotations

import numpy as np

import tests.test_h31_signed_returns_recovery1 as original


class SignedReturnsImportRecoveryTests(original.SignedReturnsRecoveryTests):
    pass
