from __future__ import annotations

import numpy as np
import scipy.stats as st

from .base import FTestResult, VarianceEqualityTest


class FisherEqualVarianceTest(VarianceEqualityTest):
    def test(self, data1: np.ndarray, data2: np.ndarray, alpha: float) -> FTestResult:
        n1, n2 = len(data1), len(data2)
        s1_sq = float(np.var(data1, ddof=1))
        s2_sq = float(np.var(data2, ddof=1))
        f_stat = s1_sq / s2_sq
        df1, df2 = n1 - 1, n2 - 1
        critical_hi = float(st.f.ppf(1 - alpha / 2, df1, df2))
        critical_lo = float(st.f.ppf(alpha / 2, df1, df2))
        critical_one = float(st.f.ppf(1 - alpha, df1, df2))
        rejected_two = f_stat < critical_lo or f_stat > critical_hi
        rejected_one = f_stat > critical_one
        return FTestResult(
            stat=f_stat,
            critical_hi=critical_hi,
            critical_lo=critical_lo,
            critical_one=critical_one,
            rejected_two_sided=rejected_two,
            rejected_one_sided=rejected_one,
        )
