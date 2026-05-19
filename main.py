from __future__ import annotations

from pathlib import Path

import numpy as np

from config import ALPHA, N1, N2
from intervals import MeanStudentInterval, VarianceChi2Interval
from ftest import FisherEqualVarianceTest
from plotting import SampleRenderer

_HERE = Path(__file__).parent


def _fmt_interval(lower: float, upper: float) -> str:
    return f"({lower:.4f}, {upper:.4f})"


def _print_table(
    data1: np.ndarray,
    data2: np.ndarray,
    mean_ci: MeanStudentInterval,
    var_ci: VarianceChi2Interval,
) -> None:
    mean1 = float(np.mean(data1))
    mean2 = float(np.mean(data2))
    var1 = float(np.var(data1, ddof=0))
    var2 = float(np.var(data2, ddof=0))
    m_ci1 = mean_ci.estimate(data1, ALPHA)
    m_ci2 = mean_ci.estimate(data2, ALPHA)
    v_ci1 = var_ci.estimate(data1, ALPHA)
    v_ci2 = var_ci.estimate(data2, ALPHA)

    col1 = f"Выборка N(0,1) n={N1}"
    col2 = f"Выборка N(0,1) n={N2}"
    w0, w1, w2 = 35, 25, 25

    sep = "-" * (w0 + w1 + w2 + 4)
    print(sep)
    print(f"{'':>{w0}} {col1:^{w1}} {col2:^{w2}}")
    print(sep)
    print(f"{'Выборочное среднее':<{w0}} {mean1:^{w1}.4f} {mean2:^{w2}.4f}")
    print(f"{'Выборочная дисперсия':<{w0}} {var1:^{w1}.4f} {var2:^{w2}.4f}")
    print(
        f"{'Доверительный интервал среднего':<{w0}}"
        f" {_fmt_interval(m_ci1.lower, m_ci1.upper):^{w1}}"
        f" {_fmt_interval(m_ci2.lower, m_ci2.upper):^{w2}}"
    )
    print(
        f"{'Доверительный интервал дисперсии':<{w0}}"
        f" {_fmt_interval(v_ci1.lower, v_ci1.upper):^{w1}}"
        f" {_fmt_interval(v_ci2.lower, v_ci2.upper):^{w2}}"
    )
    print(sep)


def _print_ftest(data1: np.ndarray, data2: np.ndarray) -> None:
    test = FisherEqualVarianceTest()
    result = test.test(data1, data2, ALPHA)

    verdict_two = "Гипотеза H0 принимается" if not result.rejected_two_sided else "Гипотеза H0 отвергается"
    verdict_one = "Гипотеза H0 принимается" if not result.rejected_one_sided else "Гипотеза H0 отвергается"

    print("\nF-тест:")
    print(f"F-статистика: {result.stat:.4f}")
    print(f"F(1 - alpha / 2): {result.critical_hi:.4f}")
    print(f"F(alpha / 2): {result.critical_lo:.4f}")
    print(f"F(1 - alpha): {result.critical_one:.4f}")
    print(f"Результат (H₁: σ₁²≠σ₂²): {verdict_two}")
    print(f"Результат (H₁': σ₁²>σ₂²): {verdict_one}")


def main() -> None:
    rng = np.random.default_rng()
    data1 = rng.standard_normal(N1)
    data2 = rng.standard_normal(N2)

    mean_ci = MeanStudentInterval()
    var_ci = VarianceChi2Interval()

    _print_table(data1, data2, mean_ci, var_ci)
    _print_ftest(data1, data2)

    renderer = SampleRenderer(_HERE / "output")
    renderer.render(data1, data2, N1, N2)


if __name__ == "__main__":
    main()
