from __future__ import annotations

import numpy as np
import scipy.stats as st

from .base import ConfidenceInterval, IntervalResult


class VarianceChi2Interval(ConfidenceInterval):
    def estimate(self, data: np.ndarray, alpha: float) -> IntervalResult:
        n = len(data)
        s2 = float(np.var(data, ddof=0))
        chi2_lo = float(st.chi2.ppf(alpha / 2, df=n - 1))
        chi2_hi = float(st.chi2.ppf(1 - alpha / 2, df=n - 1))
        lower = n * s2 / chi2_hi
        upper = n * s2 / chi2_lo
        return IntervalResult(lower=lower, upper=upper)
