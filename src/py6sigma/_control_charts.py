"""Shewhart I-MR, Xbar-R and Xbar-S charts using Minitab's standard methods."""

from dataclasses import dataclass
from math import exp, isfinite, log, pi, sqrt
from numbers import Integral
from typing import Iterable, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.special import gammaln

from ._chart_common import _plot_control_series, _validate_name, _warnings


# Exact size-two normal-range constants; larger sizes use Minitab's published table.
_D2_TWO = 2 / sqrt(pi)
_D2 = (
    _D2_TWO, 1.693, 2.059, 2.326, 2.534, 2.704, 2.847, 2.970,
    3.078, 3.173, 3.258, 3.336, 3.407, 3.472, 3.532, 3.588,
    3.640, 3.689, 3.735, 3.778, 3.819, 3.858, 3.895, 3.931,
)
_D3 = (
    sqrt(2 - 4 / pi), 0.8884, 0.8798, 0.8641, 0.8480, 0.8332, 0.8198, 0.8078,
    0.7971, 0.7873, 0.7785, 0.7704, 0.7630, 0.7562, 0.7499, 0.7441,
    0.7386, 0.7335, 0.7287, 0.7242, 0.7199, 0.7159, 0.7121, 0.7084,
)
ChartData = Iterable[float] | Iterable[Iterable[float]]
ChartTests = Literal["all"] | Iterable[int]

_TEST_DESCRIPTIONS = {
    1: "One point more than 3 standard deviations from the center line.",
    2: "9 consecutive points on the same side of the center line.",
    3: "6 consecutive points all increasing or all decreasing.",
    4: "14 consecutive points alternating up and down.",
    5: "2 of 3 consecutive points more than 2 standard deviations from the center line (same side).",
    6: "4 of 5 consecutive points more than 1 standard deviation from the center line (same side).",
    7: "15 consecutive points within 1 standard deviation of the center line (either side).",
    8: "8 consecutive points more than 1 standard deviation from the center line (either side).",
}


@dataclass(frozen=True)
class ControlChartTestResult:
    test: int
    description: str
    out_of_control: tuple[int, ...]


@dataclass(frozen=True)
class ControlChartPanel:
    chart: str
    points: tuple[float, ...]
    indices: tuple[int, ...]
    center_line: float
    lower_control_limit: float
    upper_control_limit: float
    out_of_control: tuple[int, ...]
    test_results: tuple[ControlChartTestResult, ...] = ()


@dataclass(frozen=True)
class ControlChartResult:
    chart: str
    name: str
    n: int
    subgroup_size: int
    mean: float
    sigma_within: float
    estimation_method: str
    location: ControlChartPanel
    variation: ControlChartPanel
    warnings: tuple[str, ...]
    tests: tuple[int, ...] = (1,)

    def __str__(self) -> str:
        lines = [
            f"{self.chart} Chart of {self.name}", "", "Method",
            f"Within-process sigma: {self.estimation_method}.",
            ("3-sigma control limits; Test 1 only (a point strictly outside the control limits)."
             if self.tests == (1,) else
             "3-sigma control limits; selected tests: " + ", ".join(map(str, self.tests)) + "."),
            "Observations must be in time order and independent; subgroup charts require rational subgroups.",
            "Normal-theory limits assume an approximately normal, stable underlying process.",
            f"Observations = {self.n}; subgroup size = {self.subgroup_size}",
            f"Process mean = {self.mean:.6g}; within-process sigma = {self.sigma_within:.6g}", "",
            "Control Limits",
            f"{'Chart':<12} {'LCL':>12} {'Center':>12} {'UCL':>12}",
        ]
        for panel in (self.location, self.variation):
            lines.append(
                f"{panel.chart:<12} {panel.lower_control_limit:>12.6g} "
                f"{panel.center_line:>12.6g} {panel.upper_control_limit:>12.6g}"
            )
        lines.extend(("", "Test Results (Test 1)" if self.tests == (1,) else "Tests for Special Causes"))
        for panel in (self.location, self.variation):
            if self.tests == (1,):
                failures = ", ".join(map(str, panel.out_of_control)) or "None"
                lines.append(f"{panel.chart}: points outside control limits = {failures}")
            elif not panel.test_results:
                lines.append(f"{panel.chart}: not evaluated (no applicable tests selected).")
            else:
                lines.append(f"{panel.chart}:")
                for test in panel.test_results:
                    failures = ", ".join(map(str, test.out_of_control)) or "None"
                    lines.extend((
                        f"  Test {test.test}: {test.description}",
                        f"  Failed at points: {failures}",
                    ))
        lines.extend(f"Warning: {warning}" for warning in self.warnings)
        lines.extend(("", "Conclusion:"))
        if self.variation.out_of_control:
            lines.append(
                f"Special-cause signals were detected on the {self.variation.chart} chart. "
                f"Investigate process variation before interpreting the {self.location.chart} limits."
            )
        if self.location.out_of_control:
            lines.append(f"Special-cause signals were detected on the {self.location.chart} chart.")
        if not self.variation.out_of_control and not self.location.out_of_control:
            lines.append(
                ("No special-cause signals were detected by Test 1. " if self.tests == (1,) else
                 "No special-cause signals were detected by the selected applicable tests. ") +
                "This does not prove that the process is in statistical control."
            )
        lines.append("Control limits describe process variation; they are not specification limits.")
        return "\n".join(lines)

    def plot(self) -> Figure:
        """Return a two-panel chart with shared observation/subgroup positions."""
        figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, layout="constrained")
        for ax, panel in zip(axes, (self.location, self.variation)):
            labels = {
                i: str(min(test.test for test in panel.test_results if i in test.out_of_control))
                for i in panel.out_of_control
            } if panel.test_results else None
            _plot_control_series(
                ax, panel.indices, panel.points,
                (panel.center_line,) * len(panel.points),
                (panel.lower_control_limit,) * len(panel.points),
                (panel.upper_control_limit,) * len(panel.points), panel.out_of_control,
                signal_labels=labels,
                center_label={"I": "CL", "MR": "CL", "Xbar": r"$\bar{\bar{X}}$",
                              "R": r"$\bar{R}$", "S": r"$\bar{S}$"}[panel.chart],
            )
            ax.set_ylabel({"I": "Individual value", "MR": "Moving range", "Xbar": "Sample mean",
                           "R": "Sample range", "S": "Sample StDev"}[panel.chart])
            ax.grid(axis="x", color="#dddddd", linewidth=0.5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[-1].set_xlabel("Observation" if self.subgroup_size == 1 else "Subgroup")
        axes[-1].set_xlim(0.5, len(self.location.points) + 0.5)
        figure.suptitle(f"{self.chart} Chart of {self.name}")
        note = (
            "Test 1 only; red squares mark points outside 3-sigma control limits."
            if self.tests == (1,) else
            "Red squares mark special-cause signals; labels show the lowest failed test number.\n"
            "See the report for every failed test. MR/R/S charts use only selected Tests 1-4."
        )
        figure.supxlabel(note, fontsize="small")
        return figure


def _validate_tests(tests: ChartTests) -> tuple[int, ...]:
    if isinstance(tests, str):
        if tests == "all":
            return tuple(range(1, 9))
        raise ValueError("tests must be 'all' or a non-empty iterable of test numbers 1 through 8")
    try:
        selected = tuple(tests)
    except TypeError as exc:
        raise ValueError("tests must be 'all' or a non-empty iterable of test numbers 1 through 8") from exc
    if not selected or any(
        isinstance(test, (bool, np.bool_)) or not isinstance(test, Integral) or not 1 <= test <= 8
        for test in selected
    ):
        raise ValueError("tests must be 'all' or a non-empty iterable of test numbers 1 through 8")
    return tuple(sorted({int(test) for test in selected}))


def _special_cause_tests(
    values: np.ndarray, indices: tuple[int, ...], center: float, spread: float,
    lower: float, upper: float, tests: tuple[int, ...],
) -> tuple[ControlChartTestResult, ...]:
    results = []
    for test in tests:
        failures = []
        width = {1: 1, 2: 9, 3: 6, 4: 14, 5: 3, 6: 5, 7: 15, 8: 8}[test]
        for stop in range(width, len(values) + 1):
            window = values[stop - width:stop]
            last = window[-1]
            if test == 1:
                failed = last < lower or last > upper
            elif test == 2:
                failed = np.all(window > center) or np.all(window < center)
            elif test == 3:
                failed = np.all(window[1:] > window[:-1]) or np.all(window[1:] < window[:-1])
            elif test == 4:
                increasing = window[1:] > window[:-1]
                failed = np.all(window[1:] != window[:-1]) and np.all(increasing[1:] != increasing[:-1])
            elif test in (5, 6):
                distance, needed = (2 * spread, 2) if test == 5 else (spread, 4)
                # Only a new point in the qualifying outer zone extends the pattern.
                failed = (
                    last > center + distance and np.count_nonzero(window > center + distance) >= needed
                    or last < center - distance and np.count_nonzero(window < center - distance) >= needed
                )
            elif test == 7:
                failed = np.all((window >= center - spread) & (window <= center + spread))
            else:
                failed = np.all((window < center - spread) | (window > center + spread))
            if failed:
                failures.append(indices[stop - 1])
        results.append(ControlChartTestResult(test, _TEST_DESCRIPTIONS[test], tuple(failures)))
    return tuple(results)


def _panel(chart: str, values: np.ndarray, start: int, center: float, spread: float,
           *, nonnegative: bool = False, tests: tuple[int, ...] = (1,)) -> ControlChartPanel:
    lower, upper = center - 3 * spread, center + 3 * spread
    if nonnegative:
        lower = max(0.0, lower)
    if (not np.isfinite(values).all() or not all(isfinite(v) for v in (center, lower, upper))
            or not isfinite(spread) or spread <= 0):
        raise ValueError("chart statistics and control limits must be finite with positive variation")
    indices = tuple(range(start, start + len(values)))
    results = _special_cause_tests(values, indices, center, spread, lower, upper, tests)
    return ControlChartPanel(
        chart, tuple(float(v) for v in values), indices, center, lower, upper,
        tuple(sorted({i for test in results for i in test.out_of_control})), results,
    )


def _test_warnings(tests: tuple[int, ...], variation_chart: str) -> list[str]:
    warnings = []
    if len(tests) > 1:
        warnings.append("Using multiple special-cause tests increases sensitivity and the chance of false alarms.")
    if not any(test <= 4 for test in tests):
        warnings.append(
            f"No applicable tests were selected for the {variation_chart} chart; process variation was not assessed."
        )
    return warnings


def i_mr_chart(data: Iterable[float], *, name: str = "Data", tests: ChartTests = (1,)) -> ControlChartResult:
    """Calculate I-MR limits using average moving ranges of two consecutive values."""
    _validate_name(name)
    selected = _validate_tests(tests)
    values = np.asarray(list(data), dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("I-MR data must contain at least two finite observations in a one-dimensional sequence")
    with np.errstate(over="ignore", invalid="ignore"):
        ranges = np.abs(np.diff(values))
        mean = float(np.mean(values))
        rbar = float(np.mean(ranges))
        sigma = rbar / _D2[0]
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("average moving range must be finite and positive")
    return ControlChartResult(
        "I-MR", name, len(values), 1, mean, sigma, "average moving range / d2(2)",
        _panel("I", values, 1, mean, sigma, tests=selected),
        _panel("MR", ranges, 2, rbar, _D3[0] * sigma, nonnegative=True,
               tests=tuple(test for test in selected if test <= 4)),
        tuple(_warnings(len(values), subgroups=False) + _test_warnings(selected, "MR")), selected,
    )


def _subgroups(data: ChartData, subgroup_size: int | None) -> np.ndarray:
    try:
        rows = list(data)
        if subgroup_size is None:
            values = np.asarray([list(row) for row in rows], dtype=float)
        else:
            if (isinstance(subgroup_size, (bool, np.bool_)) or not isinstance(subgroup_size, Integral)
                    or subgroup_size < 2):
                raise ValueError("subgroup_size must be an integer of at least 2")
            flat = np.asarray(rows, dtype=float)
            if flat.ndim != 1 or flat.size % subgroup_size:
                raise ValueError("flat data must contain a whole number of subgroups")
            values = flat.reshape(-1, int(subgroup_size))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "provide equal-sized subgroup rows, or flat data with an integer subgroup_size >= 2; "
            "partial subgroups are not allowed"
        ) from exc
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2
            or not np.isfinite(values).all()):
        raise ValueError("at least two equal-sized subgroups of at least two finite observations are required")
    return values


def _c4(n: int) -> float:
    constant = exp(float(gammaln(n / 2) - gammaln((n - 1) / 2)) + 0.5 * log(2 / (n - 1)))
    if not 0 < constant < 1:
        raise ValueError("the subgroup unbiasing constant cannot be computed accurately")
    return constant


def _xbar_chart(data: ChartData, subgroup_size: int | None, name: str, *,
                use_s: bool, tests: ChartTests,
                sigma_method: Literal["rbar", "sbar", "pooled"]) -> ControlChartResult:
    _validate_name(name)
    selected = _validate_tests(tests)
    values = _subgroups(data, subgroup_size)
    m, n = values.shape
    if not use_s and n > 25:
        raise ValueError("Xbar-R supports subgroup sizes 2 through 25; use Xbar-S for larger subgroups")
    with np.errstate(over="ignore", invalid="ignore"):
        means = np.mean(values, axis=1)
        mean = float(np.mean(means))
        dispersion = np.std(values, axis=1, ddof=1) if use_s else np.ptp(values, axis=1)
        constant = _c4(n) if use_s else _D2[n - 2]
        if sigma_method == "pooled":
            pooled = sqrt(float(np.mean(np.var(values, axis=1, ddof=1))))
            sigma = pooled / _c4(m * (n - 1) + 1)
            center = constant * sigma
            method = "bias-corrected pooled subgroup standard deviation (Sp / c4(m*(n-1)+1))"
        else:
            center = float(np.mean(dispersion))
            sigma = center / constant
            method = "Sbar / c4(n)" if use_s else "Rbar / d2(n)"
        spread = (sqrt(1 - constant**2) if use_s else _D3[n - 2]) * sigma
        label = "S" if use_s else "R"
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("estimated within-subgroup sigma must be finite and positive")
    warnings = _warnings(m, subgroups=True)
    if not use_s and n > 8:
        warnings.append("Xbar-S is generally preferred for subgroup sizes greater than 8.")
    warnings.extend(_test_warnings(selected, label))
    return ControlChartResult(
        f"Xbar-{label}", name, int(values.size), n, mean, sigma, method,
        _panel("Xbar", means, 1, mean, sigma / sqrt(n), tests=selected),
        _panel(label, dispersion, 1, center, spread, nonnegative=True,
               tests=tuple(test for test in selected if test <= 4)), tuple(warnings), selected,
    )


def xbar_r_chart(data: ChartData, *, subgroup_size: int | None = None,
                 name: str = "Data", tests: ChartTests = (1,),
                 sigma_method: Literal["rbar", "pooled"] = "pooled") -> ControlChartResult:
    """Calculate Xbar-R limits using bias-corrected pooled subgroup StDev by default."""
    if sigma_method not in ("rbar", "pooled"):
        raise ValueError("sigma_method must be 'rbar' or 'pooled'")
    return _xbar_chart(data, subgroup_size, name, use_s=False, tests=tests, sigma_method=sigma_method)


def xbar_s_chart(data: ChartData, *, subgroup_size: int | None = None,
                 name: str = "Data", tests: ChartTests = (1,),
                 sigma_method: Literal["sbar", "pooled"] = "pooled") -> ControlChartResult:
    """Calculate Xbar-S limits using bias-corrected pooled subgroup StDev by default."""
    if sigma_method not in ("sbar", "pooled"):
        raise ValueError("sigma_method must be 'sbar' or 'pooled'")
    return _xbar_chart(data, subgroup_size, name, use_s=True, tests=tests, sigma_method=sigma_method)
