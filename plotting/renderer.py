from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.stats as st
import matplotlib.pyplot as plt


class SampleRenderer:
    def __init__(self, output_dir: Path) -> None:
        self._out = output_dir

    def render(self, data1: np.ndarray, data2: np.ndarray, n1: int, n2: int) -> None:
        self._plot_sample(data1, n1)
        self._plot_sample(data2, n2)
        plt.show()

    def _plot_sample(self, data: np.ndarray, n: int) -> None:
        name = f"Выборка N(0,1) n={n}"

        fig_hist, ax_hist = plt.subplots()
        self._histogram(ax_hist, data, name)
        fig_hist.tight_layout()
        fig_hist.savefig(self._out / f"histogram_n{n}.jpeg", dpi=150)

        fig_box, ax_box = plt.subplots()
        self._boxplot(ax_box, data, name)
        fig_box.tight_layout()
        fig_box.savefig(self._out / f"boxplot_n{n}.jpeg", dpi=150)

    def _histogram(self, ax: plt.Axes, data: np.ndarray, title: str) -> None:
        span = data.max() - data.min()
        padding = span * 0.2 if span > 0 else 1.0
        x = np.linspace(data.min() - padding, data.max() + padding, 10_000)
        ax.hist(data, bins="fd", density=True, alpha=0.6, edgecolor="black", label="Выборка")
        ax.plot(x, st.norm.pdf(x), color="red", label="Теория")
        ax.set_title(title)
        ax.set_xlabel("Значение случайной величины")
        ax.set_ylabel("Плотность вероятности")
        ax.legend()
        ax.grid(True)

    def _boxplot(self, ax: plt.Axes, data: np.ndarray, title: str) -> None:
        ax.boxplot(data)
        ax.set_title(title)
        ax.grid(True)
