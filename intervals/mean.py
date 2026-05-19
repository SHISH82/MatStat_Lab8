from __future__ import annotations

import numpy as np
import scipy.stats as st

from .base import ConfidenceInterval, IntervalResult


class MeanStudentInterval(ConfidenceInterval):
    def estimate(self, data: np.ndarray, alpha: float) -> IntervalResult:
        n = len(data)
        x_bar = float(np.mean(data))
        s = float(np.std(data, ddof=0))
        t = float(st.t.ppf(1 - alpha / 2, df=n - 1))
        margin = s * t / np.sqrt(n - 1)
        return IntervalResult(lower=x_bar - margin, upper=x_bar + margin)
