"""One-sample sign test and confidence intervals for a median."""

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal

import numpy as np
from scipy import stats

from ._hypothesis import conclusion, conclusion_heading


@dataclass(frozen=True)
class SignConfidenceInterval:
    bounds: tuple[float, float]
    confidence_level: float
    positions: tuple[int, int] | None


@dataclass(frozen=True)
class OneSampleSignResult:
    name: str
    n: int
    median: float
    hypothesized_median: float
    alternative: Literal["two-sided", "less", "greater"]
    confidence_level: float
    n_less: int
    n_equal: int
    n_greater: int
    p_value: float | None
    p_value_method: str
    confidence_intervals: tuple[SignConfidenceInterval, ...]

    def __str__(self) -> str:
        operator = {"two-sided": "not =", "less": "<", "greater": ">"}[self.alternative]

        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        def endpoint(value: float) -> str:
            return f"{value:.4f}" if isfinite(value) else ("-inf" if value < 0 else "inf")

        intervals = table(
            ["CI for median", "Achieved Confidence", "Position"],
            [[f"({endpoint(ci.bounds[0])}, {endpoint(ci.bounds[1])})",
              f"{100 * ci.confidence_level:.2f}%",
              f"({ci.positions[0]}, {ci.positions[1]})" if ci.positions else "Interpolation"]
             for ci in self.confidence_intervals],
        )
        test = table(
            [f"Number < {self.hypothesized_median:g}", f"Number = {self.hypothesized_median:g}",
             f"Number > {self.hypothesized_median:g}", "P-Value"],
            [[str(self.n_less), str(self.n_equal), str(self.n_greater),
              "N/A" if self.p_value is None else f"{self.p_value:.3f}"]],
        )
        lines = [
            f"1-Sample Sign: {self.name}", "",
            "Method", "Tests the population median for independent continuous observations.",
            f"P-value method: {self.p_value_method}.", "",
            "Descriptive Statistics",
            table(["Variable", "N", "Median"], [[self.name, str(self.n), f"{self.median:.4f}"]]),
            "", f"{100 * self.confidence_level:g}% Two-Sided Confidence Intervals for Median",
            intervals, "", "Test",
            f"Null hypothesis         Median = {self.hypothesized_median:g}",
            f"Alternative hypothesis  Median {operator} {self.hypothesized_median:g}",
            test,
        ]
        if self.p_value is None:
            lines.append("P-value unavailable: all observations equal the hypothesized median.")
        if not any(isclose(ci.confidence_level, self.confidence_level, rel_tol=0, abs_tol=1e-12)
                   for ci in self.confidence_intervals):
            lines.append("The requested confidence level cannot be interpolated from finite sample bounds.")
        relation = {"two-sided": "different from", "less": "less than", "greater": "greater than"}[
            self.alternative
        ]
        lines.extend((
            "",
            f"{conclusion_heading(self.confidence_level)}: "
            + conclusion(self.p_value, 1 - self.confidence_level,
                         f"the population median of {self.name} is {relation} {self.hypothesized_median:g}"),
        ))
        return "\n".join(lines)


def calculate_one_sample_sign(
    data: np.ndarray,
    hypothesized_median: float,
    alternative: Literal["two-sided", "less", "greater"],
    confidence_level: float,
    name: str,
) -> OneSampleSignResult:
    n = len(data)
    median = float(np.median(data))
    if not isfinite(median):
        raise ValueError("sample median must be finite")
    less = int(np.count_nonzero(data < hypothesized_median))
    greater = int(np.count_nonzero(data > hypothesized_median))
    equal = n - less - greater
    effective_n = less + greater
    if effective_n == 0:
        p_value, method = None, "unavailable (no non-tied observations)"
    elif effective_n <= 50:
        p_value = float(stats.binomtest(greater, effective_n, 0.5, alternative=alternative).pvalue)
        method = "exact binomial"
    else:
        scale = np.sqrt(effective_n / 4)
        if alternative == "greater":
            p_value = float(stats.norm.sf((greater - 0.5 - effective_n / 2) / scale))
        elif alternative == "less":
            p_value = float(stats.norm.cdf((greater + 0.5 - effective_n / 2) / scale))
        else:
            k = min(less, greater)
            p_value = min(1.0, float(2 * stats.norm.cdf((k + 0.5 - effective_n / 2) / scale)))
        method = "normal approximation with continuity correction"

    intervals = _sign_confidence_intervals(data, confidence_level)
    return OneSampleSignResult(
        name, n, median, hypothesized_median, alternative, confidence_level,
        less, equal, greater, p_value, method, intervals,
    )


def _sign_confidence_intervals(
    data: np.ndarray, confidence_level: float,
) -> tuple[SignConfidenceInterval, ...]:
    n = len(data)
    ordered = np.sort(data)
    tail = (1 - confidence_level) / 2
    d = int(stats.binom.ppf(tail, n, 0.5))
    outer_confidence = 1 - 2 * float(stats.binom.cdf(d - 1, n, 0.5))
    outer_bounds = (
        float(ordered[d - 1]) if d else -float("inf"),
        float(ordered[n - d]) if d else float("inf"),
    )
    outer = SignConfidenceInterval(outer_bounds, outer_confidence, (d, n - d + 1))
    intervals: list[SignConfidenceInterval] = []
    if d + 1 <= n - d:
        inner_confidence = max(0.0, 1 - 2 * float(stats.binom.cdf(d, n, 0.5)))
        inner = SignConfidenceInterval(
            (float(ordered[d]), float(ordered[n - d - 1])), inner_confidence, (d + 1, n - d)
        )
        intervals.append(inner)
        if (d > 0 and inner_confidence < confidence_level < outer_confidence
                and not isclose(confidence_level, inner_confidence, rel_tol=0, abs_tol=1e-12)
                and not isclose(confidence_level, outer_confidence, rel_tol=0, abs_tol=1e-12)):
            r = (outer_confidence - confidence_level) / (outer_confidence - inner_confidence)
            weight = (n - d) * r / (d + (n - 2 * d) * r)
            lower = (1 - weight) * outer.bounds[0] + weight * inner.bounds[0]
            upper = (1 - weight) * outer.bounds[1] + weight * inner.bounds[1]
            intervals.append(SignConfidenceInterval((lower, upper), confidence_level, None))
    intervals.append(outer)
    return tuple(intervals)
