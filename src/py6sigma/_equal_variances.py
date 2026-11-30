"""Multiple-sample tests for equality of variances."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, log1p, pi, sqrt
from numbers import Real
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy import integrate, special, stats
from scipy.optimize import brentq

from ._two_variance import _display_variance_method
from ._hypothesis import conclusion, conclusion_heading


@dataclass(frozen=True)
class EqualVarianceGroup:
    group: str | Real
    n: int
    std_dev: float
    confidence_interval: tuple[float, float] | None
    comparison_interval: tuple[float, float] | None


@dataclass(frozen=True)
class EqualVarianceTest:
    method: str
    statistic: float | None
    p_value: float
    df1: int | None
    df2: int | None


@dataclass(frozen=True)
class EqualVariancesResult:
    name: str
    group_name: str
    confidence_level: float
    groups: tuple[EqualVarianceGroup, ...]
    tests: tuple[EqualVarianceTest, ...]

    def std_dev_interval_plot(
        self, ax: Axes | None = None, *, method: Literal["normal", "bonett"] = "normal"
    ) -> Axes:
        """Plot Bonferroni-adjusted intervals for the group standard deviations."""
        if method not in ("normal", "bonett"):
            raise ValueError("method must be 'normal' or 'bonett'")
        groups = sorted(self.groups, key=lambda group: str(group.group))
        intervals = []
        if method == "normal":
            tail = (1 - self.confidence_level) / (2 * len(groups))
            for group in groups:
                df = group.n - 1
                lower_quantile = float(stats.chi2.isf(tail, df))
                upper_quantile = float(stats.chi2.ppf(tail, df))
                if (not isfinite(lower_quantile) or lower_quantile <= 0
                        or not isfinite(upper_quantile) or upper_quantile <= 0):
                    raise ValueError("normal confidence interval quantiles must be finite and positive")
                lo = group.std_dev * sqrt(df / lower_quantile)
                hi = group.std_dev * sqrt(df / upper_quantile)
                if not isfinite(lo) or not isfinite(hi):
                    raise ValueError("normal confidence interval bounds must be finite")
                intervals.append((lo, hi))
        else:
            intervals = [group.confidence_interval for group in groups]

        created = ax is None
        if ax is None:
            _, ax = plt.subplots(figsize=(11, max(4, 0.4 * len(groups) + 2)))
        positions = np.arange(len(groups))[::-1]
        color = "#345b9a"
        for position, bounds in zip(positions, intervals):
            if bounds is not None:
                lo, hi = bounds
                ax.hlines(position, lo, hi, color=color)
                ax.vlines([lo, hi], position - 0.1, position + 0.1, color=color)
        ax.scatter([group.std_dev for group in groups], positions, color=color, zorder=3)
        ax.set_yticks(positions)
        ax.set_yticklabels([
            str(group.group) if bounds is not None else f"{group.group} (CI unavailable)"
            for group, bounds in zip(groups, intervals)
        ])
        ax.set_title(f"Test for Equal Variances for {self.name}")
        ax.set_ylabel(self.group_name)
        ax.set_xlabel(
            f"{100 * self.confidence_level:g}% Bonferroni Confidence Intervals "
            f"for StDevs ({'normal' if method == 'normal' else 'Bonett'})"
        )
        ax.set_xlim(left=0)
        ax.set_ylim(-0.5, len(groups) - 0.5)
        lines = []
        for test in self.tests:
            if test.method == "Multiple comparisons":
                continue
            lines.extend((
                f"{_display_variance_method(test.method)} Test",
                f"Test Statistic  {'N/A' if test.statistic is None else f'{test.statistic:.2f}'}",
                f"P-Value  {'<0.001' if test.p_value < 0.0005 else f'{test.p_value:.3f}'}",
                "",
            ))
        ax.text(
            1.03, 1, "\n".join(lines).rstrip(), transform=ax.transAxes,
            va="top", ha="left", bbox={"facecolor": "white", "edgecolor": "#777777"},
        )
        if created:
            ax.figure.tight_layout()
        return ax

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        def fmt_interval(bounds: tuple[float, float] | None) -> str:
            if bounds is None:
                return "N/A"
            return f"({bounds[0]:.3f}, {bounds[1]:.3f})"

        group_table = table(
            [self.group_name, "N", "StDev", "Bonferroni CI for StDev"],
            [[str(g.group), str(g.n), f"{g.std_dev:.3f}", fmt_interval(g.confidence_interval)]
             for g in self.groups],
        )
        test_table = table(
            ["Method", "Test Statistic", "DF1", "DF2", "P-Value"],
            [[_display_variance_method(t.method), "N/A" if t.statistic is None else f"{t.statistic:.2f}",
              "N/A" if t.df1 is None else str(t.df1),
              "N/A" if t.df2 is None else str(t.df2),
              "<0.001" if t.p_value < 0.0005 else f"{t.p_value:.3f}"]
             for t in self.tests if t.method != "Multiple comparisons"],
        )
        normal_method = "F" if len(self.groups) == 2 else "Bartlett"
        alpha = 1 - self.confidence_level
        return "\n".join((
            f"Test for Equal Variances: {self.name} by {self.group_name}", "",
            "Method",
            "Levene (any continuous distribution): uses deviations from each group median.",
            f"{normal_method} (normal): assumes normally distributed data; sensitive to non-normality.", "",
            "Null hypothesis         All variances are equal",
            "Alternative hypothesis  At least one variance is different",
            f"Significance level      Alpha = {1 - self.confidence_level:g}", "",
            f"{self.confidence_level * 100:g}% Bonferroni Confidence Intervals for Standard Deviations",
            group_table, "", "Tests", test_table,
            *(
                ("N/A: a Bonett confidence interval could not be calculated for that group.",)
                if any(g.confidence_interval is None for g in self.groups) else ()
            ),
            "", conclusion_heading(self.confidence_level, plural=True),
            *(f"{_display_variance_method(t.method)}: "
              f"{conclusion(t.p_value, alpha, 'at least one population variance differs')}"
              for t in self.tests if t.method != "Multiple comparisons"),
        ))


def _normal_range_sf(q: float, groups: int) -> float:
    if q <= 8:
        return float(stats.studentized_range.sf(q, groups, np.inf))

    def integrand(x: float) -> float:
        tail = float(special.ndtr(-x))
        if tail == 0:
            return 0.0
        ratio = min(1.0, float(special.ndtr(-x - q)) / tail)
        difference = 1.0 if ratio >= 1 else -expm1((groups - 1) * log1p(-ratio))
        return groups * exp(-x * x / 2) / sqrt(2 * pi) * tail ** (groups - 1) * difference

    points = (-np.inf, -q, -q / 2, 0, np.inf)
    return sum(
        float(integrate.quad(integrand, a, b, epsabs=1e-250, epsrel=1e-9, limit=150)[0])
        for a, b in zip(points, points[1:])
    )


def multiple_comparisons(samples: list[np.ndarray], alpha: float) -> tuple[float, list[tuple[float, float]]]:
    """Minitab-style comparison intervals and global test for three or more groups."""
    k = len(samples)
    sizes = np.array([len(sample) for sample in samples], dtype=float)
    variances = np.array([np.var(sample, ddof=1) for sample in samples], dtype=float)
    fourths = []
    for sample, size in zip(samples, sizes):
        trim = 1 / (2 * sqrt(size - 4)) if size > 5 else 0.0
        count = size * trim
        whole = int(count)
        fraction = count - whole
        ordered = np.sort(sample)
        retained = ordered[whole:len(sample) - whole]
        center = (np.sum(retained) - fraction * (retained[0] + retained[-1])) / (size - 2 * count)
        with np.errstate(over="ignore", invalid="ignore"):
            fourths.append(float(np.sum((sample - center) ** 4)))
    pair_se = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            pooled = (sizes[i] + sizes[j]) * (fourths[i] + fourths[j]) / (
                (sizes[i] - 1) * variances[i] + (sizes[j] - 1) * variances[j]
            ) ** 2
            se2 = ((pooled - (sizes[i] - 3) / sizes[i]) / (sizes[i] - 1)
                   + (pooled - (sizes[j] - 3) / sizes[j]) / (sizes[j] - 1))
            if not isfinite(se2) or se2 <= 0:
                raise ValueError("multiple comparisons require positive finite pooled kurtosis standard errors")
            pair_se[i, j] = pair_se[j, i] = sqrt(se2)
    weights = ((k - 1) * pair_se.sum(axis=1) - np.triu(pair_se, 1).sum()) / ((k - 1) * (k - 2))
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("multiple-comparison interval widths must be positive and finite")

    def intervals_at(level: float) -> tuple[np.ndarray, np.ndarray]:
        z = float(stats.norm.isf(level / 2))
        q = float(stats.studentized_range.isf(level, k, np.inf))
        if z >= min(sizes) or not isfinite(q):
            raise ValueError("confidence level is not supported for the multiple-comparison intervals")
        centers = (np.log(variances) + np.log(sizes / (sizes - z))) / 2
        widths = q * weights / (2 * sqrt(2))
        return centers - widths, centers + widths

    low, high = intervals_at(alpha)
    with np.errstate(over="ignore", under="ignore"):
        intervals = [(float(np.exp(a)), float(np.exp(b))) for a, b in zip(low, high)]
    if any(not isfinite(a) or not isfinite(b) or a <= 0 for a, b in intervals):
        raise ValueError("multiple-comparison intervals are outside the numerical range")

    if np.all(sizes == sizes[0]):
        centers = np.log(variances) / 2
        q = max(2 * sqrt(2) * abs(centers[i] - centers[j]) / (weights[i] + weights[j])
                for i in range(k) for j in range(i + 1, k))
        p_value = _normal_range_sf(q, k)
    else:
        def overlap(q: float) -> float:
            p = _normal_range_sf(q, k)
            z = float(stats.norm.isf(p / 2))
            if not isfinite(z) or z >= min(sizes):
                raise ValueError("multiple-comparison p-value is outside the numerical range")
            centers = (np.log(variances) + np.log(sizes / (sizes - z))) / 2
            widths = q * weights / (2 * sqrt(2))
            lo, hi = centers - widths, centers + widths
            return max(max(lo[i] - hi[j], lo[j] - hi[i])
                       for i in range(k) for j in range(i + 1, k))

        if overlap(0) <= 0:
            p_value = 1.0
        else:
            upper = 1.0
            max_z = float(min(sizes) * (1 - 1e-10))
            while stats.norm.isf(_normal_range_sf(upper, k) / 2) < max_z and overlap(upper) > 0:
                upper *= 2
            if stats.norm.isf(_normal_range_sf(upper, k) / 2) >= max_z:
                upper = float(brentq(
                    lambda q: float(stats.norm.isf(_normal_range_sf(q, k) / 2)) - max_z,
                    0, upper,
                ))
            if overlap(upper) > 0:
                raise ValueError("multiple-comparison p-value is outside the numerical range")
            root = float(brentq(overlap, 0, upper))
            p_value = _normal_range_sf(root, k)
    if not isfinite(p_value) or not 0 <= p_value <= 1:
        raise ValueError("multiple-comparison p-value must be finite and between 0 and 1")
    return p_value, intervals
