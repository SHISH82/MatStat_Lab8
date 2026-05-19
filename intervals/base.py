from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IntervalResult:
    lower: float
    upper: float


class ConfidenceInterval(ABC):
    @abstractmethod
    def estimate(self, data: np.ndarray, alpha: float) -> IntervalResult: ...
