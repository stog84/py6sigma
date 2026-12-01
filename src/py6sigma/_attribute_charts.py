"""Binomial and Poisson attribute control charts."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ._chart_common import _plot_control_series, _validate_name, _warnings


@dataclass(frozen=True)
class AttributeControlChartResult:
    chart: str
    name: str
    counts: tuple[int, ...]
    subgroup_sizes: tuple[float, ...]
    estimate: float
    points: tuple[float, ...]
    center_lines: tuple[float, ...]
    lower_control_limits: tuple[float, ...]
    upper_control_limits: tuple[float, ...]
    out_of_control: tuple[int, ...]
    warnings: tuple[str, ...]

    def __str__(self) -> str:
        binomial = self.chart in ("P", "NP")
        label = "Proportion defective" if binomial else "Mean defects per inspection unit"
        assumption = (
            "Binomial: independent items, each classified once as defective or nondefective; common probability."
            if binomial else
            "Poisson: independent defects at a common rate per inspection unit; multiple defects per unit allowed."
        )
        lines = [
            f"{self.chart} Chart of {self.name}", "", "Method",
            "3-sigma control limits; Test 1 only (a point strictly outside the control limits).",
            assumption, "Subgroups must be in collection order.",
            f"{label} = {self.estimate:.6g}",
        ]
        if self.chart == "C":
            lines.append("All subgroups must have the same inspection exposure.")
        lines.extend((
            "", "Plotted Points and Control Limits",
            f"{'Subgroup':>8} {'Count':>10} {'Size':>10} {'Point':>12} "
            f"{'LCL':>12} {'Center':>12} {'UCL':>12}",
        ))
        for i, (count, size, point, lower, center, upper) in enumerate(zip(
            self.counts, self.subgroup_sizes, self.points, self.lower_control_limits,
            self.center_lines, self.upper_control_limits,
        ), start=1):
            lines.append(
                f"{i:>8} {count:>10} {size:>10.6g} {point:>12.6g} "
                f"{lower:>12.6g} {center:>12.6g} {upper:>12.6g}"
            )
        lines.extend((
            "", "Test Results (Test 1)",
            "Points outside control limits = " + (", ".join(map(str, self.out_of_control)) or "None"),
        ))
        lines.extend(f"Warning: {warning}" for warning in self.warnings)
        conclusion = (
            "Special-cause signals were detected; investigate the flagged subgroups."
            if self.out_of_control else
            "No special-cause signals were detected by Test 1. "
            "This does not prove that the process is in statistical control."
        )
        lines.extend(("", f"Conclusion: {conclusion}",
                      "Control limits describe process variation; they are not specification limits."))
        return "\n".join(lines)

    def plot(self) -> Figure:
        """Return a single-panel chart with subgroup-specific limits."""
        figure, ax = plt.subplots(figsize=(11, 6), layout="constrained")
        indices = tuple(range(1, len(self.points) + 1))
        _plot_control_series(
            ax, indices, self.points, self.center_lines, self.lower_control_limits,
            self.upper_control_limits, self.out_of_control,
        )
        ax.set(
            title=f"{self.chart} Chart of {self.name}", xlabel="Subgroup",
            ylabel={"P": "Proportion defective", "NP": "Number of defectives",
                    "C": "Number of defects", "U": "Defects per unit"}[self.chart],
            xlim=(0.5, len(self.points) + 0.5),
        )
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", color="#dddddd", linewidth=0.5)
        note = "Test 1 only; red squares mark points outside 3-sigma control limits."
        if any("zero" in warning for warning in self.warnings):
            note += "\nEstimated model variance is zero; limits have collapsed."
        figure.supxlabel(note, fontsize="small")
        return figure


def _counts(data: Iterable[float]) -> tuple[int, ...]:
    values = list(data)
    if len(values) < 2:
        raise ValueError("at least two subgroup counts are required")
    counts = []
    for value in values:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not 0 <= value <= 2**53 or int(value) != value):
            raise ValueError("counts must be finite nonnegative integers no greater than 2**53")
        counts.append(int(value))
    if sum(counts) > 2**53:
        raise ValueError("the total count must not exceed 2**53")
    return tuple(counts)


def _sizes(sizes: float | Iterable[float], count: int, *, binomial: bool) -> np.ndarray:
    if isinstance(sizes, Real):
        values = [sizes] * count
    else:
        try:
            values = list(sizes)
        except TypeError as exc:
            raise ValueError("subgroup_sizes must be a positive number or one size per subgroup") from exc
    if len(values) != count:
        raise ValueError("subgroup_sizes must match the number of subgroup counts")
    for value in values:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not 0 < value <= 2**53 or binomial and int(value) != value):
            raise ValueError(
                "subgroup sizes must be positive finite integers" if binomial else
                "inspection exposures must be positive finite numbers"
            )
    array = np.asarray(values, dtype=float)
    total = sum(int(v) for v in values) if binomial else float(np.sum(array))
    if total > 2**53:
        raise ValueError("the total subgroup size or exposure must not exceed 2**53")
    return array


def _attribute_chart(
    data: Iterable[float], sizes: float | Iterable[float], name: str,
    chart: Literal["P", "NP", "C", "U"],
) -> AttributeControlChartResult:
    _validate_name(name)
    counts = _counts(data)
    binomial = chart in ("P", "NP")
    sizes_array = _sizes(sizes, len(counts), binomial=binomial)
    observed = np.asarray(counts, dtype=float)
    if binomial and np.any(observed > sizes_array):
        raise ValueError("defective counts cannot exceed their subgroup sizes")
    total = sum(counts)
    total_size = float(np.sum(sizes_array))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        estimate = total / total_size
        if binomial:
            nondefective = (total_size - total) / total_size
            expected = sizes_array * estimate
            if chart == "P":
                points = observed / sizes_array
                centers = np.full(len(counts), estimate)
                spreads = np.sqrt(estimate * nondefective / sizes_array)
                maximum = np.ones(len(counts))
            else:
                points = observed
                centers = expected
                spreads = np.sqrt(expected * nondefective)
                maximum = sizes_array
            lowers = np.maximum(0, centers - 3 * spreads)
            uppers = np.minimum(maximum, centers + 3 * spreads)
        else:
            expected = sizes_array * estimate
            points = observed if chart == "C" else observed / sizes_array
            centers = np.full(len(counts), estimate)
            spreads = np.sqrt(estimate) / np.sqrt(sizes_array)
            lowers = np.maximum(0, centers - 3 * spreads)
            uppers = centers + 3 * spreads
    if not isfinite(estimate) or not all(
        np.isfinite(values).all() for values in (points, centers, spreads, lowers, uppers)
    ):
        raise ValueError("attribute chart estimates, plotted points and limits must be finite")
    warnings = _warnings(len(counts), subgroups=True)
    if np.all(spreads == 0):
        warnings.append(
            "Estimated model variance is zero and control limits have collapsed. "
            "Collect a more informative baseline before interpreting stability."
        )
    if np.any(expected < 5) or binomial and np.any(sizes_array - expected < 5):
        warnings.append(
            "Some expected counts are below 5; normal-approximation 3-sigma limits "
            "may have inaccurate false-alarm rates."
        )
    return AttributeControlChartResult(
        chart, name, counts, tuple(float(v) for v in sizes_array), estimate,
        tuple(float(v) for v in points), tuple(float(v) for v in centers),
        tuple(float(v) for v in lowers), tuple(float(v) for v in uppers),
        tuple(int(i + 1) for i in np.flatnonzero((points < lowers) | (points > uppers))),
        tuple(warnings),
    )


def p_chart(defectives: Iterable[float], subgroup_sizes: float | Iterable[float],
            *, name: str = "Data") -> AttributeControlChartResult:
    """Monitor defective proportions with constant or variable numbers inspected."""
    return _attribute_chart(defectives, subgroup_sizes, name, "P")


def np_chart(defectives: Iterable[float], subgroup_sizes: float | Iterable[float],
             *, name: str = "Data") -> AttributeControlChartResult:
    """Monitor defective counts with binomial limits for each subgroup size."""
    return _attribute_chart(defectives, subgroup_sizes, name, "NP")


def c_chart(defects: Iterable[float], *, name: str = "Data") -> AttributeControlChartResult:
    """Monitor counts of multiple defects with equal inspection exposure per subgroup."""
    return _attribute_chart(defects, 1, name, "C")


def u_chart(defects: Iterable[float], subgroup_sizes: float | Iterable[float],
            *, name: str = "Data") -> AttributeControlChartResult:
    """Monitor defects per unit with constant or variable positive inspection exposures."""
    return _attribute_chart(defects, subgroup_sizes, name, "U")
