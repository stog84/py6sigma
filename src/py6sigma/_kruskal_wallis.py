"""Kruskal-Wallis rank test for independent groups."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real

import numpy as np
from scipy import stats

from ._hypothesis import conclusion, conclusion_heading


@dataclass(frozen=True)
class KruskalWallisGroup:
    group: str | Real
    n: int
    median: float
    mean_rank: float
    z_value: float


@dataclass(frozen=True)
class KruskalWallisResult:
    name: str
    group_name: str
    confidence_level: float
    groups: tuple[KruskalWallisGroup, ...]
    overall_mean_rank: float
    degrees_of_freedom: int
    statistic: float
    p_value: float
    statistic_unadjusted: float
    p_value_unadjusted: float
    tie_correction: float
    has_ties: bool

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(header), *(len(row[i]) for row in rows))
                      for i, header in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        def format_p(value: float) -> str:
            return "<0.001" if value < 0.0005 else f"{value:.3f}"

        def format_median(value: float) -> str:
            return f"{value:.6g}" if value != 0 and (abs(value) < 0.005 or abs(value) >= 1e9) else f"{value:.2f}"

        ordered = sorted(
            self.groups,
            key=lambda group: (1, group.group) if isinstance(group.group, str) else (0, group.group),
        )
        rows = [[str(group.group), str(group.n), format_median(group.median),
                 f"{group.mean_rank:.1f}", f"{group.z_value:.2f}"] for group in ordered]
        rows.append(["Overall", str(sum(group.n for group in self.groups)), "",
                     f"{self.overall_mean_rank:.1f}", ""])
        h_values = [f"H = {self.statistic_unadjusted:.2f}  DF = {self.degrees_of_freedom}  "
                    f"P = {format_p(self.p_value_unadjusted)}"]
        if self.has_ties:
            h_values.append(f"H = {self.statistic:.2f}  DF = {self.degrees_of_freedom}  "
                            f"P = {format_p(self.p_value)}  (adjusted for ties)")
        alpha = 1 - self.confidence_level
        lines = [
            f"Kruskal-Wallis Test: {self.name} versus {self.group_name}", "",
            f"Kruskal-Wallis Test on {self.name}", "",
            table([self.group_name, "N", "Median", "Ave Rank", "Z"], rows), "",
            *h_values, "",
            "Test",
            "Null hypothesis (H0)         Group distributions are identical",
            "Alternative hypothesis (Ha)  Group rank distributions differ",
            f"Significance level      Alpha = {alpha:g}",
        ]
        if any(group.n < 5 for group in self.groups):
            lines.append("Warning: a group has fewer than 5 observations; "
                         "the chi-square approximation may be unreliable.")
        lines.extend(["", f"{conclusion_heading(self.confidence_level, plural=self.has_ties)}:"])
        claim = "group rank distributions differ"
        if self.has_ties:
            lines.append("Not adjusted for ties: " + conclusion(self.p_value_unadjusted, alpha, claim))
            lines.append("Adjusted for ties: " + conclusion(self.p_value, alpha, claim))
        else:
            lines.append(conclusion(self.p_value, alpha, claim))
        return "\n".join(lines)


def calculate_kruskal_wallis(
    samples: list[np.ndarray],
    labels: list[str | Real],
    *,
    name: str,
    group_name: str,
    confidence_level: float,
) -> KruskalWallisResult:
    pooled = np.concatenate(samples)
    ranks = stats.rankdata(pooled, method="average")
    correction = float(stats.tiecorrect(ranks))
    if not isfinite(correction) or correction <= 0:
        raise ValueError("Kruskal-Wallis test requires variation in the pooled observations")
    total = pooled.size
    overall = (total + 1) / 2
    offset = 0
    summaries = []
    rank_deviation_sum = 0.0
    for label, sample in zip(labels, samples):
        n = len(sample)
        mean_rank = float(np.mean(ranks[offset:offset + n]))
        with np.errstate(over="ignore", invalid="ignore"):
            median = float(np.median(sample))
        if not isfinite(median):
            raise ValueError("group median must be finite")
        z_value = (mean_rank - overall) / sqrt((total + 1) * (total / n - 1) / 12)
        summaries.append(KruskalWallisGroup(label, n, median, mean_rank, z_value))
        rank_deviation_sum += n * (mean_rank - overall) ** 2
        offset += n
    statistic_unadjusted = 12 * rank_deviation_sum / (total * (total + 1))
    statistic = statistic_unadjusted / correction
    df = len(samples) - 1
    p_value = float(stats.chi2.sf(statistic, df))
    p_value_unadjusted = float(stats.chi2.sf(statistic_unadjusted, df))
    if not all(isfinite(x) for x in (statistic, statistic_unadjusted, p_value, p_value_unadjusted)):
        raise ValueError("Kruskal-Wallis statistics must be finite")
    return KruskalWallisResult(
        name, group_name, confidence_level, tuple(summaries), overall, df, statistic,
        p_value, statistic_unadjusted, p_value_unadjusted, correction,
        np.unique(pooled).size < total,
    )
