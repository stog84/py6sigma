"""Minitab-style tests and Wald intervals for two independent proportions."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from typing import Literal

import numpy as np
from scipy import stats

from ._hypothesis import conclusion, conclusion_heading
from ._one_proportion import _validate_counts


@dataclass(frozen=True)
class TwoProportionResult:
    name1: str
    name2: str
    events1: int
    trials1: int
    events2: int
    trials2: int
    proportion1: float
    proportion2: float
    difference: float
    hypothesized_difference: float
    alternative: Literal["two-sided", "less", "greater"]
    confidence_level: float
    pooled: bool
    standard_error: float
    test_standard_error: float
    confidence_interval: tuple[float, float] | None
    statistic: float | None
    p_value: float | None
    fisher_p_value: float | None
    warnings: tuple[str, ...]

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        def p_text(value: float | None) -> str:
            if value is None:
                return "N/A"
            return "<0.001" if value < 0.0005 else f"{value:.3f}"

        level = f"{100 * self.confidence_level:g}%"
        interval_label = f"{level} CI for Difference"
        if self.alternative != "two-sided":
            interval_label = f"{level} {'Lower' if self.alternative == 'greater' else 'Upper'} Bound"
        if self.confidence_interval is None:
            interval = "N/A"
        elif self.alternative == "two-sided":
            interval = f"({self.confidence_interval[0]:.6f}, {self.confidence_interval[1]:.6f})"
        else:
            interval = f"{self.confidence_interval[0 if self.alternative == 'greater' else 1]:.6f}"
        test_rows = [
            ["Normal approximation", "N/A" if self.statistic is None else f"{self.statistic:.2f}",
             p_text(self.p_value)],
        ]
        if self.fisher_p_value is not None:
            test_rows.append(["Fisher's exact", "", p_text(self.fisher_p_value)])
        operator = {"two-sided": "not =", "less": "<", "greater": ">"}[self.alternative]
        lines = [
            f"2 Proportions: {self.name1} and {self.name2}", "", "Method",
            f"p1: event proportion for {self.name1}",
            f"p2: event proportion for {self.name2}",
            "Difference = p1 - p2",
            f"Z-test uses {'a pooled estimate' if self.pooled else 'separate estimates'} of p; no continuity correction.",
            "Confidence bounds use separate estimates (Wald normal approximation).",
            "Assumes independent samples and independent Bernoulli trials within each sample.", "",
            "Descriptive Statistics",
            table(["Sample", "N", "Event", "Sample p"], [
                [self.name1, str(self.trials1), str(self.events1), f"{self.proportion1:.6f}"],
                [self.name2, str(self.trials2), str(self.events2), f"{self.proportion2:.6f}"],
            ]), "", "Estimation for Difference",
            table(["Difference", interval_label], [[f"{self.difference:.6f}", interval]]), "",
            "Test",
            f"Null hypothesis         p1 - p2 = {self.hypothesized_difference:g}",
            f"Alternative hypothesis  p1 - p2 {operator} {self.hypothesized_difference:g}",
            table(["Method", "Z-Value", "P-Value"], test_rows),
        ]
        if self.hypothesized_difference != 0:
            lines.append("Fisher's exact test is not applicable to a nonzero hypothesized difference.")
        lines.extend(f"Warning: {warning}" for warning in self.warnings)
        if self.hypothesized_difference == 0:
            relation = {"two-sided": "differs from", "less": "is less than", "greater": "is greater than"}[
                self.alternative
            ]
            claim = f"the population event proportion for {self.name1} {relation} that for {self.name2}"
        else:
            relation = {"two-sided": "different from", "less": "less than", "greater": "greater than"}[
                self.alternative
            ]
            claim = (
                f"the population proportion difference ({self.name1} - {self.name2}) "
                f"is {relation} {self.hypothesized_difference:g}"
            )
        lines.extend((
            "", f"{conclusion_heading(self.confidence_level, plural=True)}:",
            "Normal approximation: " + conclusion(self.p_value, 1 - self.confidence_level, claim),
        ))
        if self.fisher_p_value is not None:
            lines.append("Fisher's exact: " + conclusion(self.fisher_p_value, 1 - self.confidence_level, claim))
        return "\n".join(lines)


def two_proportion_test(
    events1: int,
    trials1: int,
    events2: int,
    trials2: int,
    *,
    hypothesized_difference: float = 0.0,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    confidence_level: float = 0.95,
    pooled: bool = False,
    name1: str = "Sample 1",
    name2: str = "Sample 2",
) -> TwoProportionResult:
    """Compare two independent event proportions; the difference is sample 1 minus sample 2."""
    events1, trials1 = _validate_counts(events1, trials1)
    events2, trials2 = _validate_counts(events2, trials2)
    if trials1 + trials2 > 2**53:
        raise ValueError("the combined number of trials must not exceed 2**53")
    if (isinstance(hypothesized_difference, (bool, np.bool_)) or not isinstance(hypothesized_difference, Real)
            or not isfinite(hypothesized_difference) or not -1 <= hypothesized_difference <= 1):
        raise ValueError("hypothesized_difference must be a finite number between -1 and 1")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
    if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
            or not isfinite(confidence_level) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
    alpha = 1 - float(confidence_level)
    if not 0 < alpha < 1:
        raise ValueError("confidence_level cannot be represented accurately at this precision")
    if not isinstance(pooled, bool):
        raise ValueError("pooled must be a boolean")
    if pooled and hypothesized_difference != 0:
        raise ValueError("pooled estimation requires a hypothesized difference of zero")
    for name in (name1, name2):
        if not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name:
            raise ValueError("sample names must be non-empty single-line strings")
    if name1 == name2:
        raise ValueError("sample names must be distinct")

    p1, p2 = events1 / trials1, events2 / trials2
    difference = p1 - p2
    se = sqrt(
        p1 * ((trials1 - events1) / trials1) / trials1
        + p2 * ((trials2 - events2) / trials2) / trials2
    )
    if pooled:
        combined = (events1 + events2) / (trials1 + trials2)
        non_event = (trials1 + trials2 - events1 - events2) / (trials1 + trials2)
        test_se = sqrt(combined * non_event * (1 / trials1 + 1 / trials2))
    else:
        test_se = se
    warnings = []
    if min(events1, trials1 - events1, events2, trials2 - events2) < 5:
        warnings.append(
            "At least one sample has fewer than 5 events or non-events. "
            "The normal approximation and confidence bounds may be unreliable."
        )
    if se == 0:
        interval = None
        warnings.append("Confidence bounds are unavailable because the estimated standard error is zero.")
    else:
        critical = float(stats.norm.isf(alpha / 2 if alternative == "two-sided" else alpha))
        lower = difference - critical * se if alternative != "less" else -float("inf")
        upper = difference + critical * se if alternative != "greater" else float("inf")
        interval = (lower, upper)
    if test_se == 0:
        statistic = p_value = None
        warnings.append("The normal Z-test is unavailable because its estimated standard error is zero.")
    else:
        statistic = (difference - float(hypothesized_difference)) / test_se
        p_value = float(
            2 * stats.norm.sf(abs(statistic)) if alternative == "two-sided"
            else stats.norm.cdf(statistic) if alternative == "less" else stats.norm.sf(statistic)
        )
    fisher_p_value = None
    if hypothesized_difference == 0:
        fisher_p_value = float(stats.fisher_exact(
            [[events1, trials1 - events1], [events2, trials2 - events2]], alternative=alternative,
        ).pvalue)
    if (not isfinite(se) or not isfinite(test_se)
            or statistic is not None and not isfinite(statistic)
            or any(value is not None and (not isfinite(value) or not 0 <= value <= 1)
                   for value in (p_value, fisher_p_value))
            or interval is not None and (
                alternative != "less" and not isfinite(interval[0])
                or alternative != "greater" and not isfinite(interval[1])
            )):
        raise ValueError("two-proportion statistics, p-values and calculated confidence bounds must be finite")
    return TwoProportionResult(
        name1, name2, events1, trials1, events2, trials2, p1, p2, difference,
        float(hypothesized_difference), alternative, float(confidence_level), pooled,
        se, test_se, interval, statistic, p_value, fisher_p_value, tuple(warnings),
    )
