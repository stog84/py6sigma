"""Mood's median test for independent groups."""

from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real
from typing import Literal

import numpy as np
from scipy import stats

from ._hypothesis import conclusion, conclusion_heading
from ._one_sample_sign import _sign_confidence_intervals


@dataclass(frozen=True)
class MoodMedianGroup:
    group: str | Real
    n: int
    median: float
    n_lower: int
    n_upper: int
    iqr: float
    confidence_interval: tuple[float, float]
    achieved_confidence: float


@dataclass(frozen=True)
class MoodMedianResult:
    name: str
    group_name: str
    confidence_level: float
    overall_median: float
    groups: tuple[MoodMedianGroup, ...]
    statistic: float
    degrees_of_freedom: int
    p_value: float
    ties: Literal["below", "above"]
    min_expected_count: float

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        lower, upper = ("N <= Overall Median", "N > Overall Median") if self.ties == "below" else (
            "N < Overall Median", "N >= Overall Median"
        )
        summaries = table(
            [self.group_name, "N", "Median", lower, upper, "Q3 - Q1",
             f"{100 * self.confidence_level:g}% Median CI", "CI Confidence"],
            [[str(g.group), str(g.n), f"{g.median:.4f}", str(g.n_lower), str(g.n_upper),
              f"{g.iqr:.4f}", f"({g.confidence_interval[0]:.4f}, {g.confidence_interval[1]:.4f})",
              f"{100 * g.achieved_confidence:.2f}%"] for g in self.groups],
        )
        alpha = 1 - self.confidence_level
        p = "<0.001" if self.p_value < 0.0005 else f"{self.p_value:.3f}"
        lines = [
            f"Mood's Median Test: {self.name} by {self.group_name}", "",
            "Method",
            "Pearson chi-square test of counts relative to the overall median; no continuity correction.",
            "Interpretation of median differences assumes independent groups with similar shapes and spreads.",
            f"Observations equal to the overall median are counted {self.ties}.", "",
            "Descriptive Statistics", summaries,
            f"Overall median = {self.overall_median:.4f}", "",
            "Test",
            "Null hypothesis         All population medians are equal",
            "Alternative hypothesis  At least one population median differs",
            f"Significance level      Alpha = {alpha:g}",
            f"DF = {self.degrees_of_freedom}  Chi-Square = {self.statistic:.2f}  P-Value  {p}",
        ]
        if self.min_expected_count < 5:
            lines.append(
                f"Warning: minimum expected count is {self.min_expected_count:.2f}; "
                "the chi-square approximation may be unreliable."
            )
        if any(not isclose(g.achieved_confidence, self.confidence_level, abs_tol=1e-12, rel_tol=0)
               for g in self.groups):
            lines.append("Some median intervals have an achieved confidence different from the requested level.")
        lines.extend((
            "",
            f"{conclusion_heading(self.confidence_level)}: "
            + conclusion(self.p_value, alpha, "at least one population median differs"),
        ))
        return "\n".join(lines)


def calculate_moods_median(
    samples: list[np.ndarray],
    labels: list[str | Real],
    *,
    name: str,
    group_name: str,
    confidence_level: float,
    ties: Literal["below", "above"],
) -> MoodMedianResult:
    with np.errstate(over="ignore", invalid="ignore"):
        overall_median = float(np.median(np.concatenate(samples)))
    if not isfinite(overall_median):
        raise ValueError("overall median must be finite")
    counts = np.array([
        [np.count_nonzero(sample <= overall_median) if ties == "below"
         else np.count_nonzero(sample < overall_median) for sample in samples],
        [np.count_nonzero(sample > overall_median) if ties == "below"
         else np.count_nonzero(sample >= overall_median) for sample in samples],
    ])
    if np.any(counts.sum(axis=1) == 0):
        raise ValueError(
            "both sides of the overall median must contain observations; "
            "try the other ties setting if observations equal the median"
        )
    chi_square, p_value, df, expected = stats.chi2_contingency(counts, correction=False)
    if not isfinite(float(chi_square)) or not isfinite(float(p_value)):
        raise ValueError("Mood's median test statistic and p-value must be finite")

    summaries = []
    for i, (label, sample) in enumerate(zip(labels, samples)):
        with np.errstate(over="ignore", invalid="ignore"):
            median = float(np.median(sample))
            q1, q3 = np.percentile(sample, [25, 75], method="weibull")
            iqr = float(q3 - q1)
            intervals = _sign_confidence_intervals(sample, confidence_level)
        finite_intervals = [
            interval for interval in intervals if all(isfinite(x) for x in interval.bounds)
        ]
        if not isfinite(median) or not isfinite(iqr) or not finite_intervals:
            raise ValueError("group median, interquartile range and confidence interval must be finite")
        selected = min(finite_intervals, key=lambda ci: abs(ci.confidence_level - confidence_level))
        summaries.append(MoodMedianGroup(
            label, len(sample), median, int(counts[0, i]), int(counts[1, i]),
            iqr, selected.bounds, selected.confidence_level,
        ))
    return MoodMedianResult(
        name, group_name, confidence_level, overall_median, tuple(summaries),
        float(chi_square), int(df), float(p_value), ties, float(np.min(expected)),
    )
