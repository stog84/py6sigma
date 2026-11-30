"""Mann-Whitney test for two independent samples."""

from dataclasses import dataclass
from math import floor, isfinite, sqrt
from typing import Literal

import numpy as np
from scipy import stats

from ._hypothesis import conclusion_heading


@dataclass(frozen=True)
class MannWhitneyResult:
    name1: str
    name2: str
    n1: int
    n2: int
    median1: float
    median2: float
    difference: float
    confidence_interval: tuple[float, float]
    confidence_level: float
    achieved_confidence: float
    alternative: Literal["two-sided", "less", "greater"]
    w_statistic: float
    u_statistic: float
    p_value: float
    p_value_unadjusted: float
    has_ties: bool

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        def fmt(value: float) -> str:
            return f"{value:.4f}" if isfinite(value) else ("-inf" if value < 0 else "inf")

        def p_fmt(value: float) -> str:
            return "<0.001" if value < 0.0005 else f"{value:.3f}"

        sample_table = table(
            ["Sample", "N", "Median"],
            [[self.name1, str(self.n1), fmt(self.median1)],
             [self.name2, str(self.n2), fmt(self.median2)]],
        )
        lower, upper = self.confidence_interval
        if self.alternative == "two-sided":
            interval_label = "CI for Difference"
            interval = f"({fmt(lower)}, {fmt(upper)})"
        elif self.alternative == "greater":
            interval_label = "Lower Bound"
            interval = fmt(lower)
        else:
            interval_label = "Upper Bound"
            interval = fmt(upper)
        estimation = table(
            ["Difference", interval_label, "Achieved Confidence"],
            [[fmt(self.difference), interval, f"{100 * self.achieved_confidence:.2f}%"]],
        )
        rows = [["Not adjusted for ties" if self.has_ties else "Normal approximation",
                 f"{self.w_statistic:.2f}", p_fmt(self.p_value_unadjusted)]]
        if self.has_ties:
            rows.append(["Adjusted for ties", f"{self.w_statistic:.2f}", p_fmt(self.p_value)])
        test = table(["Method", "W-Value", "P-Value"], rows)
        operator = {"two-sided": "not =", "less": "<", "greater": ">"}[self.alternative]
        alpha = 1 - self.confidence_level
        evidence = "sufficient" if self.p_value <= alpha else "insufficient"
        conclusion = {
            "two-sided": f"the distributions of {self.name1} and {self.name2} differ",
            "less": f"values from {self.name1} tend to be lower than those from {self.name2}",
            "greater": f"values from {self.name1} tend to be higher than those from {self.name2}",
        }[self.alternative]
        return "\n".join((
            f"Mann-Whitney: {self.name1}, {self.name2}", "",
            "Method",
            "Independent samples; normal approximation with continuity correction.",
            "Median difference interpretation requires similarly shaped distributions.", "",
            "Descriptive Statistics", sample_table, "",
            f"Estimation for Difference ({100 * self.confidence_level:g}% confidence)",
            "Difference = median of pairwise differences (sample 1 - sample 2)",
            estimation, "",
            "Test",
            "Null hypothesis         Distribution of sample 1 = distribution of sample 2",
            f"Alternative hypothesis  Location of sample 1 {operator} location of sample 2",
            test,
            "Confidence level is approximate; interval is not adjusted for ties.",
            "",
            f"{conclusion_heading(self.confidence_level)}: There is {evidence} evidence to conclude that {conclusion}.",
        ))


def calculate_mann_whitney(
    first: np.ndarray,
    second: np.ndarray,
    *,
    alternative: Literal["two-sided", "less", "greater"],
    confidence_level: float,
    name1: str,
    name2: str,
) -> MannWhitneyResult:
    n1, n2 = len(first), len(second)
    pooled = np.concatenate((first, second))
    ranks = stats.rankdata(pooled, method="average")
    w = float(np.sum(ranks[:n1]))
    u = w - n1 * (n1 + 1) / 2
    _, tie_counts = np.unique(pooled, return_counts=True)
    has_ties = bool(np.any(tie_counts > 1))
    total = n1 + n2
    variance = n1 * n2 * (total + 1) / 12
    ties = tie_counts.astype(float)
    adjusted_variance = n1 * n2 / 12 * (
        total + 1 - float(np.sum(ties**3 - ties)) / (total * (total - 1))
    )
    if not isfinite(adjusted_variance) or adjusted_variance <= 0:
        raise ValueError("Mann-Whitney test requires positive finite pooled rank variance")

    def p_value(std: float) -> float:
        centered = u - n1 * n2 / 2
        if alternative == "greater":
            return float(stats.norm.sf((centered - 0.5) / std))
        if alternative == "less":
            return float(stats.norm.cdf((centered + 0.5) / std))
        return min(1.0, float(2 * stats.norm.sf((abs(centered) - 0.5) / std)))

    unadjusted = p_value(sqrt(variance))
    adjusted = p_value(sqrt(adjusted_variance))
    with np.errstate(over="ignore", invalid="ignore"):
        differences = np.sort((first[:, None] - second[None, :]).ravel())
        median1, median2 = float(np.median(first)), float(np.median(second))
        difference = float(np.median(differences))
    if not np.isfinite(differences).all() or not all(isfinite(x) for x in (median1, median2, difference)):
        raise ValueError("sample medians and pairwise differences must be finite")

    count = n1 * n2
    critical = float(stats.norm.isf((1 - confidence_level) / 2)
                     if alternative == "two-sided" else stats.norm.ppf(confidence_level))
    k = floor(count / 2 + 0.5 - critical * sqrt(variance))
    max_k = (count + 1) // 2 if alternative == "two-sided" else count
    k = max(0, min(k, max_k))
    if k == 0:
        interval = (-float("inf"), float("inf"))
        achieved = 1.0
    else:
        z = (k - 0.5 - count / 2) / sqrt(variance)
        achieved = (1 - 2 * float(stats.norm.cdf(z)) if alternative == "two-sided"
                    else float(stats.norm.sf(z)))
        lower = float(differences[k - 1]) if alternative != "less" else -float("inf")
        upper = float(differences[count - k]) if alternative != "greater" else float("inf")
        interval = (lower, upper)
    return MannWhitneyResult(
        name1, name2, n1, n2, median1, median2, difference, interval,
        confidence_level, achieved, alternative, w, u, adjusted, unadjusted, has_ties,
    )
