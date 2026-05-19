from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FTestResult:
    stat: float
    critical_hi: float
    critical_lo: float
    critical_one: float
    rejected_two_sided: bool
    rejected_one_sided: bool


class VarianceEqualityTest(ABC):
    @abstractmethod
    def test(self, data1: np.ndarray, data2: np.ndarray, alpha: float) -> FTestResult: ...
