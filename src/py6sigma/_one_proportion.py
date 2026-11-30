"""Exact one-proportion intervals and hypothesis tests."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Callable, Literal

import numpy as np
from scipy import optimize, stats

from ._hypothesis import conclusion, conclusion_heading


Alternative = Literal["two-sided", "less", "greater"]


def _opposite_tail(x: int, n: int, p: float) -> tuple[float, int]:
    tail = float(stats.binom.sf(x - 1, n, p))
    if tail == 0:
        return tail, -1
    quantile = n if tail == 1 else int(stats.binom.ppf(tail, n, p))
    index = quantile if stats.binom.cdf(quantile, n, p) <= tail else quantile - 1
    return tail, min(index, x - 1)


def _root(function: Callable[[float], float], left: float, right: float) -> float:
    return float(optimize.brentq(
        function, left, right, xtol=np.nextafter(0.0, 1.0),
        rtol=4 * np.finfo(float).eps, maxiter=500,
    ))


def _blaker_lower_bound(x: int, n: int, alpha: float) -> float:
    if x == 0:
        return 0.0
    start = float(stats.beta.ppf(alpha / 2, x, n - x + 1))
    if not 0 < start < 1:
        raise ValueError("confidence bound cannot be computed accurately at this precision")
    _, index = _opposite_tail(x, n, start)
    if index >= x - 1:
        return start
    # The first jump after the Clopper-Pearson bound already exceeds alpha.
    jump = _root(
        lambda p: stats.binom.sf(x - 1, n, p) - stats.binom.cdf(index + 1, n, p),
        start, 1.0,
    )
    def excess(p: float) -> float:
        return float(stats.binom.sf(x - 1, n, p) + stats.binom.cdf(index, n, p) - alpha)
    return _root(excess, start, jump) if excess(jump) >= 0 else jump


def _adjusted_blaker_p_value(x: int, n: int, p: float) -> float:
    if p > x / n:
        return _adjusted_blaker_p_value(n - x, n, 1 - p)
    if p == 0:
        return 1.0 if x == 0 else 0.0
    tail, index = _opposite_tail(x, n, p)
    if index >= x - 1:
        return 1.0
    current = tail + float(stats.binom.cdf(index, n, p))
    if index < 0:
        return current
    # The adjusted p-value also includes the largest preceding jump, making
    # the test agree with the convex-hull Blaker confidence interval.
    jump = _root(
        lambda q: stats.binom.sf(x - 1, n, q) - stats.binom.cdf(index, n, q),
        0.0, p,
    )
    return min(1.0, max(current, 2 * float(stats.binom.sf(x - 1, n, jump))))


@dataclass(frozen=True)
class OneProportionResult:
    name: str
    events: int
    trials: int
    sample_proportion: float
    hypothesized_proportion: float | None
    alternative: Alternative
    confidence_level: float
    confidence_interval: tuple[float, float]
    method: str
    p_value: float | None

    def __str__(self) -> str:
        level = f"{100 * self.confidence_level:g}%"
        lower, upper = self.confidence_interval
        if self.alternative == "two-sided":
            interval_label = f"{level} CI for p"
            interval = f"({lower:.6f}, {upper:.6f})"
        elif self.alternative == "less":
            interval_label = f"{level} upper bound"
            interval = f"{upper:.6f}"
        else:
            interval_label = f"{level} lower bound"
            interval = f"{lower:.6f}"
        headers = ["Variable", "N", "Event", "Sample p", interval_label]
        values = [self.name, str(self.trials), str(self.events),
                  f"{self.sample_proportion:.6f}", interval]
        widths = [max(len(h), len(v)) for h, v in zip(headers, values)]
        def row(items: list[str]) -> str:
            return "  ".join(
                item.ljust(width) if i == 0 else item.rjust(width)
                for i, (item, width) in enumerate(zip(items, widths))
            ).rstrip()
        lines = [
            f"1 Proportion: {self.name}", "", "Method",
            f"{self.method}.",
            "Assumes independent Bernoulli trials with a common event probability.", "",
            "Descriptive Statistics", row(headers), row(values),
        ]
        if self.hypothesized_proportion is not None:
            operator = {"two-sided": "not =", "less": "<", "greater": ">"}[self.alternative]
            relation = {"two-sided": "different from", "less": "less than", "greater": "greater than"}[
                self.alternative
            ]
            assert self.p_value is not None
            p_text = "<0.001" if self.p_value < 0.0005 else f"{self.p_value:.3f}"
            lines.extend((
                "", "Test",
                f"Null hypothesis         p = {self.hypothesized_proportion:g}",
                f"Alternative hypothesis  p {operator} {self.hypothesized_proportion:g}",
                f"P-Value = {p_text}", "",
                f"{conclusion_heading(self.confidence_level)}: "
                + conclusion(
                    self.p_value, 1 - self.confidence_level,
                    f"the population proportion for {self.name} is {relation} {self.hypothesized_proportion:g}",
                ),
            ))
        return "\n".join(lines)


def _validate_counts(events: int, trials: int) -> tuple[int, int]:
    for value, label in ((events, "events"), (trials, "trials")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError(f"{label} must be an integer")
    events, trials = int(events), int(trials)
    if trials < 1 or not 0 <= events <= trials or trials > 2**53:
        raise ValueError("trials must be positive and at most 2**53; events must be between 0 and trials")
    return events, trials


def one_proportion_test(
    events: int,
    trials: int,
    hypothesized_proportion: float | None = None,
    *,
    alternative: Alternative = "two-sided",
    confidence_level: float = 0.95,
    name: str = "Event",
) -> OneProportionResult:
    """Estimate or test a population proportion from summarized event counts."""
    events, trials = _validate_counts(events, trials)
    if hypothesized_proportion is not None and (
        isinstance(hypothesized_proportion, (bool, np.bool_))
        or not isinstance(hypothesized_proportion, Real)
        or not isfinite(hypothesized_proportion) or not 0 <= hypothesized_proportion <= 1
    ):
        raise ValueError("hypothesized_proportion must be a finite number between 0 and 1")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
    if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
            or not isfinite(confidence_level) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
    if not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name:
        raise ValueError("name must be a non-empty single-line string")
    alpha = 1 - float(confidence_level)
    if not 0 < alpha < 1:
        raise ValueError("confidence_level cannot be represented accurately at this precision")
    if alternative == "two-sided":
        lower = _blaker_lower_bound(events, trials, alpha)
        upper = 1 - _blaker_lower_bound(trials - events, trials, alpha)
        method = "Adjusted Blaker exact method"
    else:
        lower = (0.0 if alternative == "less" or events == 0 else
                 float(stats.beta.ppf(alpha, events, trials - events + 1)))
        upper = (1.0 if alternative == "greater" or events == trials else
                 float(stats.beta.isf(alpha, events + 1, trials - events)))
        method = "Clopper-Pearson exact method"
    if not isfinite(lower) or not isfinite(upper) or not 0 <= lower <= upper <= 1:
        raise ValueError("confidence bounds must be finite probabilities")
    if hypothesized_proportion is None:
        p_value = None
    elif alternative == "two-sided":
        p_value = _adjusted_blaker_p_value(events, trials, float(hypothesized_proportion))
    else:
        p_value = float(stats.binomtest(
            events, trials, float(hypothesized_proportion), alternative=alternative,
        ).pvalue)
    if p_value is not None and (not isfinite(p_value) or not 0 <= p_value <= 1):
        raise ValueError("p-value must be a finite probability")
    return OneProportionResult(
        name, events, trials, events / trials,
        None if hypothesized_proportion is None else float(hypothesized_proportion),
        alternative, float(confidence_level), (lower, upper), method, p_value,
    )
