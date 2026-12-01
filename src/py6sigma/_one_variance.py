"""One-sample variance calculations and reports."""

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Literal

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from ._hypothesis import conclusion, conclusion_heading
from ._two_variance import _display_variance_method


@dataclass(frozen=True)
class OneVarianceResult:
    n: int
    std_dev: float
    variance: float
    hypothesized_std_dev: float
    alternative: Literal["two-sided", "less", "greater"]
    confidence_level: float
    confidence_interval: tuple[float, float]
    statistic: float
    degrees_of_freedom: int
    p_value: float
    name: str
    bonett_confidence_interval: tuple[float, float] | None = None
    bonett_p_value: float | None = None

    def __str__(self) -> str:
        operators = {"two-sided": "not =", "less": "<", "greater": ">"}
        level = f"{self.confidence_level * 100:g}%"

        def row(items: list[str], widths: list[int]) -> str:
            return "  ".join(
                item.ljust(width) if index == 0 else item.rjust(width)
                for index, (item, width) in enumerate(zip(items, widths))
            ).rstrip()

        if self.alternative == "two-sided":
            interval_label = f"{level} CI"
        else:
            bound_name = "Lower" if self.alternative == "greater" else "Upper"
            interval_label = f"{level} {bound_name} Bound"

        def format_interval(interval: tuple[float, float] | None, *, variance: bool = False) -> str:
            if interval is None:
                return "N/A"
            lower, upper = interval
            if variance:
                lower, upper = lower * lower, upper * upper
            if self.alternative == "two-sided":
                return f"({lower:.2f}, {upper:.2f})"
            return f"{lower if self.alternative == 'greater' else upper:.2f}"

        descriptive_headers = ["Variable", "N", "StDev", "Variance"]
        descriptive_values = [
            self.name,
            str(self.n),
            f"{self.std_dev:.2f}",
            f"{self.variance:.2f}",
        ]
        widths = [
            max(len(header), len(value))
            for header, value in zip(descriptive_headers, descriptive_values)
        ]
        lines = [
            f"1-Variance Test: {self.name}",
            "",
            f"Test of sigma = {self.hypothesized_std_dev:g} "
            f"vs {operators[self.alternative]} {self.hypothesized_std_dev:g}",
            f"Null hypothesis         sigma = {self.hypothesized_std_dev:g}",
            f"Alternative hypothesis  sigma {operators[self.alternative]} {self.hypothesized_std_dev:g}",
            "",
            "Descriptive Statistics",
            row(descriptive_headers, widths),
            row(descriptive_values, widths),
        ]

        test_headers = [
            "Method", f"{interval_label} for sigma", f"{interval_label} for variance",
            "Test Statistic", "DF", "P-Value",
        ]
        test_values = [
            [
                _display_variance_method("Bonett"), format_interval(self.bonett_confidence_interval),
                format_interval(self.bonett_confidence_interval, variance=True),
                "N/A", "N/A", "N/A" if self.bonett_p_value is None else f"{self.bonett_p_value:.3f}",
            ],
            [
                _display_variance_method("Chi-Square"), format_interval(self.confidence_interval),
                format_interval(self.confidence_interval, variance=True),
                f"{self.statistic:.2f}", str(self.degrees_of_freedom), f"{self.p_value:.3f}",
            ],
        ]
        test_widths = [
            max(len(header), *(len(values[index]) for values in test_values))
            for index, header in enumerate(test_headers)
        ]
        lines.extend(("", "Test", row(test_headers, test_widths), *(
            row(values, test_widths) for values in test_values
        )))
        alpha = 1 - self.confidence_level
        relation = {"two-sided": "different from", "less": "less than", "greater": "greater than"}[
            self.alternative
        ]
        claim = f"the population standard deviation of {self.name} is {relation} {self.hypothesized_std_dev:g}"
        lines.extend((
            "", conclusion_heading(self.confidence_level, plural=True),
            f"{_display_variance_method('Bonett')}: {conclusion(self.bonett_p_value, alpha, claim)}",
            f"{_display_variance_method('Chi-Square')}: {conclusion(self.p_value, alpha, claim)}",
        ))
        return "\n".join(lines)


# Preserve the historical class reference in serialized results.
OneVarianceResult.__module__ = "py6sigma.analysis"


def calculate_one_variance(
    data: np.ndarray,
    hypothesized_std_dev: float,
    *,
    alternative: Literal["two-sided", "less", "greater"],
    confidence_level: float,
    name: str,
) -> OneVarianceResult:
    """Calculate results for a sample and parameters validated by the facade."""
    n = int(data.size)
    degrees_of_freedom = n - 1
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        std_dev = float(np.std(data, ddof=1))
        variance = float(np.square(std_dev))
        statistic = float(
            degrees_of_freedom
            * np.square(std_dev / hypothesized_std_dev)
        )
    if (
        not isfinite(std_dev)
        or std_dev <= 0
        or not isfinite(variance)
        or variance <= 0
        or not isfinite(statistic)
    ):
        raise ValueError("sample standard deviation, variance, and test statistic must be finite and positive")

    if alternative == "two-sided":
        lower_tail = float(stats.chi2.cdf(statistic, degrees_of_freedom))
        upper_tail = float(stats.chi2.sf(statistic, degrees_of_freedom))
        p_value = min(1.0, 2 * min(lower_tail, upper_tail))
        lower_quantile = float(
            stats.chi2.ppf((1 + confidence_level) / 2, degrees_of_freedom)
        )
        upper_quantile = float(
            stats.chi2.ppf((1 - confidence_level) / 2, degrees_of_freedom)
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            confidence_interval = (
                float(std_dev * np.sqrt(degrees_of_freedom / lower_quantile)),
                float(std_dev * np.sqrt(degrees_of_freedom / upper_quantile)),
            )
    elif alternative == "greater":
        p_value = float(stats.chi2.sf(statistic, degrees_of_freedom))
        quantile = float(stats.chi2.ppf(confidence_level, degrees_of_freedom))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            lower_bound = float(std_dev * np.sqrt(degrees_of_freedom / quantile))
        confidence_interval = (lower_bound, float("inf"))
    else:
        p_value = float(stats.chi2.cdf(statistic, degrees_of_freedom))
        quantile = float(stats.chi2.ppf(1 - confidence_level, degrees_of_freedom))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            upper_bound = float(std_dev * np.sqrt(degrees_of_freedom / quantile))
        confidence_interval = (0.0, upper_bound)

    bonett_confidence_interval = None
    bonett_p_value = None
    trim_proportion = 1 / (2 * sqrt(n - 4)) if n > 5 else 0.0
    trimmed_mean = float(stats.trim_mean(data, trim_proportion))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        standardized_fourth_moment = float(
            np.sum(np.power((data - trimmed_mean) / std_dev, 4))
        )
        kurtosis_estimate = n * standardized_fourth_moment / degrees_of_freedom**2
        bonett_se_squared = (
            kurtosis_estimate - (n - 3) / n
        ) / degrees_of_freedom

    if isfinite(bonett_se_squared) and bonett_se_squared > 0:
        bonett_se = sqrt(bonett_se_squared)
        alpha = 1 - confidence_level
        z_value = float(
            stats.norm.isf(alpha / 2 if alternative == "two-sided" else alpha)
        )
        if n > z_value:
            correction = n / (n - z_value)
            log_center = log(correction) + log(variance)
            lower_log_variance = log_center - z_value * correction * bonett_se
            upper_log_variance = log_center + z_value * correction * bonett_se
            max_log_variance = 2 * log(float(np.finfo(float).max))
            if upper_log_variance <= max_log_variance:
                lower_bound = exp(lower_log_variance / 2)
                upper_bound = exp(upper_log_variance / 2)
                if alternative == "greater":
                    bonett_confidence_interval = (lower_bound, float("inf"))
                elif alternative == "less":
                    bonett_confidence_interval = (0.0, upper_bound)
                else:
                    bonett_confidence_interval = (lower_bound, upper_bound)

        log_null_variance = 2 * log(float(hypothesized_std_dev))

        def bonett_log_bound(sign: int, z: float) -> float:
            correction = n / (n - z)
            return (
                log(correction)
                + log(variance)
                + sign * z * correction * bonett_se
                - log_null_variance
            )

        lower_turning_point = n - bonett_se * n**2
        upper_bound_at_zero = bonett_log_bound(1, 0)

        if alternative == "greater":
            lower_at_turn = bonett_log_bound(-1, lower_turning_point)
            if lower_at_turn < 0:
                bonett_p_value = 1.0
            elif lower_at_turn == 0:
                bonett_p_value = float(stats.norm.sf(lower_turning_point))
            else:
                upper_search_limit = float(np.nextafter(float(n), 0.0))
                if bonett_log_bound(-1, upper_search_limit) >= 0:
                    bonett_p_value = 0.0
                else:
                    root = brentq(
                        lambda z: bonett_log_bound(-1, z),
                        lower_turning_point,
                        upper_search_limit,
                    )
                    bonett_p_value = float(stats.norm.sf(root))
        elif alternative == "less":
            if upper_bound_at_zero == 0:
                root = 0.0
            elif upper_bound_at_zero < 0:
                upper_search_limit = float(np.nextafter(float(n), 0.0))
                if bonett_log_bound(1, upper_search_limit) <= 0:
                    root = upper_search_limit
                else:
                    root = brentq(
                        lambda z: bonett_log_bound(1, z),
                        0,
                        upper_search_limit,
                    )
            else:
                lower_search_limit = -1.0
                while bonett_log_bound(1, lower_search_limit) >= 0:
                    lower_search_limit *= 2
                root = brentq(
                    lambda z: bonett_log_bound(1, z),
                    lower_search_limit,
                    0,
                )
            bonett_p_value = float(stats.norm.sf(root))
        else:
            lower_search_start = max(0.0, lower_turning_point)
            lower_at_start = bonett_log_bound(-1, lower_search_start)
            alpha_lower = 1.0
            if lower_at_start == 0:
                alpha_lower = float(stats.norm.sf(lower_search_start))
            elif lower_at_start > 0:
                upper_search_limit = float(np.nextafter(float(n), 0.0))
                if bonett_log_bound(-1, upper_search_limit) >= 0:
                    alpha_lower = 0.0
                else:
                    root = brentq(
                        lambda z: bonett_log_bound(-1, z),
                        lower_search_start,
                        upper_search_limit,
                    )
                    alpha_lower = float(stats.norm.sf(root))

            alpha_upper = 1.0
            if upper_bound_at_zero == 0:
                alpha_upper = 0.5
            elif upper_bound_at_zero < 0:
                upper_search_limit = float(np.nextafter(float(n), 0.0))
                if bonett_log_bound(1, upper_search_limit) <= 0:
                    alpha_upper = 0.0
                else:
                    root = brentq(
                        lambda z: bonett_log_bound(1, z),
                        0,
                        upper_search_limit,
                    )
                    alpha_upper = float(stats.norm.sf(root))
            bonett_p_value = min(1.0, 2 * min(alpha_lower, alpha_upper))

    if alternative == "greater":
        valid_interval = (
            isfinite(confidence_interval[0])
            and confidence_interval[0] >= 0
            and confidence_interval[1] == float("inf")
        )
    elif alternative == "less":
        valid_interval = (
            confidence_interval[0] == 0
            and isfinite(confidence_interval[1])
            and confidence_interval[1] >= 0
        )
    else:
        valid_interval = (
            all(isfinite(bound) and bound >= 0 for bound in confidence_interval)
            and confidence_interval[0] <= confidence_interval[1]
        )
    if not isfinite(p_value) or not valid_interval:
        raise ValueError("test p-value and finite confidence bounds must be valid")
    if bonett_p_value is not None and (
        not isfinite(bonett_p_value) or not 0 <= bonett_p_value <= 1
    ):
        raise ValueError("Bonett p-value must be between 0 and 1")
    return OneVarianceResult(
        n=n,
        std_dev=std_dev,
        variance=variance,
        hypothesized_std_dev=float(hypothesized_std_dev),
        alternative=alternative,
        confidence_level=float(confidence_level),
        confidence_interval=confidence_interval,
        statistic=statistic,
        degrees_of_freedom=degrees_of_freedom,
        p_value=p_value,
        name=name,
        bonett_confidence_interval=bonett_confidence_interval,
        bonett_p_value=bonett_p_value,
    )
