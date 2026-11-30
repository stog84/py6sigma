"""Descriptive statistics, normality tests, capability and plots."""

from dataclasses import dataclass
from inspect import signature
from math import exp, isfinite, log, sqrt
from numbers import Integral, Real
from os import PathLike
from typing import Iterable, Literal, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats
from scipy.optimize import brentq
from statsmodels.sandbox.stats.runs import runstest_1samp
from statsmodels.stats.diagnostic import normal_ad

from ._two_variance import TwoVarianceResult, _display_variance_method, calculate_two_variance
from ._equal_variances import EqualVarianceGroup, EqualVarianceTest, EqualVariancesResult, multiple_comparisons
from ._one_sample_sign import OneSampleSignResult, calculate_one_sample_sign
from ._mann_whitney import MannWhitneyResult, calculate_mann_whitney
from ._moods_median import MoodMedianResult, calculate_moods_median
from ._correlation import CorrelationResult, calculate_correlation
from ._regression import LinearRegressionResult, calculate_linear_regression, calculate_polynomial_regression
from ._hypothesis import conclusion, conclusion_heading
from ._one_proportion import OneProportionResult, one_proportion_test
from ._two_proportion import TwoProportionResult, two_proportion_test


_ANDERSON_NORMAL_SIGNIFICANCE_LEVELS = (15.0, 10.0, 5.0, 2.5, 1.0)
_ANDERSON_NORMAL_ASYMPTOTIC_CRITICAL_VALUES = (0.561, 0.631, 0.752, 0.873, 1.035)
_ANDERSON_SUPPORTS_METHOD = "method" in signature(stats.anderson).parameters


def _validate_significance_level(value: float) -> float:
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or not 0 < value < 1):
        raise ValueError("significance_level must be a finite number between 0 and 1, exclusive")
    return float(value)


@dataclass(frozen=True)
class DescriptiveResult:
    n: int
    mean: float
    median: float
    std_dev: float
    minimum: float
    maximum: float
    q1: float
    q3: float
    p10: float
    p50: float
    p90: float
    skewness: float
    kurtosis: float


@dataclass(frozen=True)
class TestResult:
    statistic: float
    p_value: float


@dataclass(frozen=True)
class ShapiroResult(TestResult):
    significance_level: float = 0.05
    name: str = "Data"

    def __str__(self) -> str:
        return "\n".join((
            f"Shapiro-Wilk Normality Test: {self.name}", "",
            "Null hypothesis         The population is normally distributed",
            "Alternative hypothesis  The population is not normally distributed",
            f"W = {self.statistic:.4f}  P-Value = {self.p_value:.4g}", "",
            f"{conclusion_heading(1 - self.significance_level)}: "
            + conclusion(self.p_value, self.significance_level, "the population is not normally distributed"),
        ))


@dataclass(frozen=True)
class OneSampleTResult:
    n: int
    mean: float
    std_dev: float
    standard_error: float
    hypothesized_mean: float
    alternative: Literal["two-sided", "less", "greater"]
    confidence_level: float
    confidence_interval: tuple[float, float]
    statistic: float
    degrees_of_freedom: int
    p_value: float
    name: str

    def __str__(self) -> str:
        operators = {"two-sided": "not =", "less": "<", "greater": ">"}
        level = f"{self.confidence_level * 100:g}%"
        if self.alternative == "two-sided":
            interval_header = f"{level} CI"
            interval_top = ""
            interval_value = f"({self.confidence_interval[0]:.2f}, {self.confidence_interval[1]:.2f})"
        else:
            interval_top = f"{level} {'Lower' if self.alternative == 'greater' else 'Upper'}"
            interval_header = "Bound"
            bound = self.confidence_interval[0 if self.alternative == "greater" else 1]
            interval_value = f"{bound:.2f}"
        headers = ["Variable", "N", "Mean", "StDev", "SE Mean", interval_header, "T", "P"]
        values = [
            self.name, str(self.n), f"{self.mean:.2f}", f"{self.std_dev:.2f}",
            f"{self.standard_error:.2f}", interval_value, f"{self.statistic:.2f}", f"{self.p_value:.3f}",
        ]
        widths = [max(len(header), len(value)) for header, value in zip(headers, values)]
        widths[5] = max(widths[5], len(interval_top))

        def row(items: list[str]) -> str:
            return "  ".join(
                item.ljust(width) if index == 0 else item.rjust(width)
                for index, (item, width) in enumerate(zip(items, widths))
            ).rstrip()

        lines = [
            f"One-Sample T: {self.name}",
            "",
            f"Test of mu = {self.hypothesized_mean:g} vs {operators[self.alternative]} {self.hypothesized_mean:g}",
            f"Null hypothesis         mu = {self.hypothesized_mean:g}",
            f"Alternative hypothesis  mu {operators[self.alternative]} {self.hypothesized_mean:g}",
            "",
        ]
        if interval_top:
            lines.append(row(["", "", "", "", "", interval_top, "", ""]))
        lines.extend((row(headers), row(values)))
        relation = {
            "two-sided": "different from",
            "less": "less than",
            "greater": "greater than",
        }[self.alternative]
        evidence = (
            "sufficient evidence"
            if self.p_value <= 1 - self.confidence_level
            else "insufficient evidence"
        )
        lines.extend((
            "",
            f"{conclusion_heading(self.confidence_level)}: "
            f"There is {evidence} to conclude that the population mean of {self.name} "
            f"is {relation} {self.hypothesized_mean}.",
        ))
        return "\n".join(lines)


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


@dataclass(frozen=True)
class TwoSampleTResult:
    n1: int
    n2: int
    mean1: float
    mean2: float
    std_dev1: float
    std_dev2: float
    mean_difference: float
    standard_error: float
    alternative: Literal["two-sided", "less", "greater"]
    confidence_level: float
    confidence_interval: tuple[float, float]
    statistic: float
    degrees_of_freedom: float
    p_value: float
    equal_var: bool
    name1: str
    name2: str

    def __str__(self) -> str:
        operators = {"two-sided": "not =", "less": "<", "greater": ">"}
        level = f"{self.confidence_level * 100:g}%"

        def format_value(value: float) -> str:
            return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.2f}"

        if self.alternative == "two-sided":
            interval = (
                f"{level} CI for difference: "
                f"({format_value(self.confidence_interval[0])}, "
                f"{format_value(self.confidence_interval[1])})"
            )
        else:
            bound_name = "lower" if self.alternative == "greater" else "upper"
            bound = self.confidence_interval[
                0 if self.alternative == "greater" else 1
            ]
            interval = f"{level} {bound_name} bound for difference: {format_value(bound)}"
        groups = (
            (
                self.name1,
                self.n1,
                self.mean1,
                self.std_dev1,
                self.std_dev1 / np.sqrt(self.n1),
            ),
            (
                self.name2,
                self.n2,
                self.mean2,
                self.std_dev2,
                self.std_dev2 / np.sqrt(self.n2),
            ),
        )
        headers = ["", "N", "Mean", "StDev", "SE Mean"]
        rows = [
            [
                name,
                str(n),
                format_value(mean),
                format_value(std_dev),
                format_value(standard_error),
            ]
            for name, n, mean, std_dev, standard_error in groups
        ]
        widths = [
            max(len(header), *(len(row[index]) for row in rows))
            for index, header in enumerate(headers)
        ]

        def row(values: list[str]) -> str:
            return "  ".join(
                value.ljust(width) if index == 0 else value.rjust(width)
                for index, (value, width) in enumerate(zip(values, widths))
            ).rstrip()

        df = (
            f"{self.degrees_of_freedom:.0f}"
            if self.degrees_of_freedom.is_integer()
            else f"{self.degrees_of_freedom:.2f}"
        )
        lines = [
            f"Two-Sample T-Test and CI: {self.name1}, {self.name2}",
            "",
            f"Two-Sample T for {self.name1} vs {self.name2}",
            "",
            row(headers),
            *(row(values) for values in rows),
            "",
            f"Difference = mu ({self.name1}) - mu ({self.name2})",
            "Null hypothesis         Difference = 0",
            f"Alternative hypothesis  Difference {operators[self.alternative]} 0",
            f"Estimate for difference: {format_value(self.mean_difference)}",
            interval,
            f"T-Test of difference = 0 (vs {operators[self.alternative]}): "
            f"T-Value = {self.statistic:.2f}  P-Value = {self.p_value:.3f}  DF = {df}",
        ]
        if self.equal_var:
            pooled_std_dev = self.standard_error / np.sqrt(1 / self.n1 + 1 / self.n2)
            lines.append(f"Both use Pooled StDev = {pooled_std_dev:.4f}")
        else:
            lines.append("Welch method used; equal variances are not assumed.")
        lines.extend((
            "",
        ))
        conclusion = {
            "two-sided": (
                f"the population means of {self.name1} and {self.name2} are different"
            ),
            "less": (
                f"the population mean of {self.name1} is less than that of {self.name2}"
            ),
            "greater": (
                f"the population mean of {self.name1} is greater than that of {self.name2}"
            ),
        }[self.alternative]
        evidence = (
            "sufficient evidence"
            if self.p_value <= 1 - self.confidence_level
            else "insufficient evidence"
        )
        lines.extend((
            f"{conclusion_heading(self.confidence_level)}: "
            f"There is {evidence} to conclude that {conclusion}.",
        ))
        return "\n".join(lines)


@dataclass(frozen=True)
class PairedTResult:
    n: int
    mean1: float
    mean2: float
    std_dev1: float
    std_dev2: float
    mean_difference: float
    std_dev_difference: float
    standard_error: float
    alternative: Literal["two-sided", "less", "greater"]
    confidence_level: float
    confidence_interval: tuple[float, float]
    statistic: float
    degrees_of_freedom: int
    p_value: float
    name1: str
    name2: str

    def __str__(self) -> str:
        operators = {"two-sided": "not =", "less": "<", "greater": ">"}
        level = f"{self.confidence_level * 100:g}%"

        def format_value(value: float) -> str:
            return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.2f}"

        if self.alternative == "two-sided":
            interval = (
                f"{level} CI for mean difference: "
                f"({format_value(self.confidence_interval[0])}, "
                f"{format_value(self.confidence_interval[1])})"
            )
        else:
            bound_name = "lower" if self.alternative == "greater" else "upper"
            bound = self.confidence_interval[
                0 if self.alternative == "greater" else 1
            ]
            interval = (
                f"{level} {bound_name} bound for mean difference: "
                f"{format_value(bound)}"
            )

        standard_error1 = self.std_dev1 / np.sqrt(self.n)
        standard_error2 = self.std_dev2 / np.sqrt(self.n)
        headers = ["", "N", "Mean", "StDev", "SE Mean"]
        rows = [
            [
                self.name1,
                str(self.n),
                format_value(self.mean1),
                format_value(self.std_dev1),
                format_value(standard_error1),
            ],
            [
                self.name2,
                str(self.n),
                format_value(self.mean2),
                format_value(self.std_dev2),
                format_value(standard_error2),
            ],
            [
                "Difference",
                str(self.n),
                format_value(self.mean_difference),
                format_value(self.std_dev_difference),
                format_value(self.standard_error),
            ],
        ]
        widths = [
            max(len(header), *(len(row[index]) for row in rows))
            for index, header in enumerate(headers)
        ]

        def row(values: list[str]) -> str:
            return "  ".join(
                value.ljust(width) if index == 0 else value.rjust(width)
                for index, (value, width) in enumerate(zip(values, widths))
            ).rstrip()

        conclusion = {
            "two-sided": (
                f"the mean difference ({self.name1} - {self.name2}) is different from 0"
            ),
            "less": (
                f"the mean of {self.name1} is less than the mean of {self.name2}"
            ),
            "greater": (
                f"the mean of {self.name1} is greater than the mean of {self.name2}"
            ),
        }[self.alternative]
        evidence = (
            "sufficient evidence"
            if self.p_value <= 1 - self.confidence_level
            else "insufficient evidence"
        )
        lines = [
            f"Paired T-Test and CI: {self.name1}, {self.name2}",
            "",
            f"Paired T for {self.name1} - {self.name2}",
            "",
            row(headers),
            *(row(values) for values in rows),
            "",
            "Null hypothesis         Mean difference = 0",
            f"Alternative hypothesis  Mean difference {operators[self.alternative]} 0",
            interval,
            f"T-Test of mean difference = 0 (vs {operators[self.alternative]}): "
            f"T-Value = {self.statistic:.2f}  "
            f"P-Value = {self.p_value:.3f}  DF = {self.degrees_of_freedom}",
            "",
            f"{conclusion_heading(self.confidence_level)}: "
            f"There is {evidence} to conclude that {conclusion}.",
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class AnovaGroupResult:
    group: str | Real
    n: int
    mean: float
    std_dev: float | None
    standard_error: float | None


@dataclass(frozen=True)
class OneWayAnovaResult:
    response_name: str
    group_name: str
    groups: tuple[AnovaGroupResult, ...]
    df_factor: int
    ss_factor: float
    ms_factor: float
    df_error: int
    ss_error: float
    ms_error: float
    f_statistic: float
    p_value: float
    df_total: int
    ss_total: float
    significance_level: float

    def __str__(self) -> str:
        def format_value(value: float | None) -> str:
            if value is None:
                return "*"
            return f"{value:.2f}"

        headers = ["Level", "N", "Mean", "StDev"]
        group_rows = [
            [
                str(group.group),
                str(group.n),
                format_value(group.mean),
                format_value(group.std_dev),
            ]
            for group in self.groups
        ]
        group_widths = [
            max(len(header), *(len(row[index]) for row in group_rows))
            for index, header in enumerate(headers)
        ]

        def format_row(values: list[str], widths: list[int]) -> str:
            return "  ".join(
                value.ljust(width) if index == 0 else value.rjust(width)
                for index, (value, width) in enumerate(zip(values, widths))
            ).rstrip()

        table_headers = ["Source", "DF", "SS", "MS", "F", "P"]
        anova_rows = [
            [
                "Factor",
                str(self.df_factor),
                f"{self.ss_factor:.0f}",
                f"{self.ms_factor:.0f}",
                f"{self.f_statistic:.2f}",
                f"{self.p_value:.3f}",
            ],
            ["Error", str(self.df_error), f"{self.ss_error:.0f}", f"{self.ms_error:.0f}", "", ""],
            ["Total", str(self.df_total), f"{self.ss_total:.0f}", "", "", ""],
        ]
        table_widths = [
            max(len(header), *(len(row[index]) for row in anova_rows))
            for index, header in enumerate(table_headers)
        ]
        r_squared = self.ss_factor / self.ss_total
        adjusted_r_squared = 1 - self.ms_error / (self.ss_total / self.df_total)
        pooled_std_dev = float(np.sqrt(self.ms_error))
        return "\n".join((
            f"One-way ANOVA: {self.response_name} by {self.group_name}",
            "",
            "Null hypothesis         All population means are equal",
            "Alternative hypothesis  At least one population mean differs",
            f"Significance level      Alpha = {self.significance_level:g}",
            "",
            format_row(table_headers, table_widths),
            *(format_row(row, table_widths) for row in anova_rows),
            "",
            f"S = {pooled_std_dev:.2f}  "
            f"R-Sq = {r_squared * 100:.2f}%  "
            f"R-Sq(adj) = {adjusted_r_squared * 100:.2f}%",
            "",
            f"Individual {(1 - self.significance_level) * 100:g}% CIs For Mean "
            "Based on Pooled StDev",
            "",
            format_row(headers, group_widths),
            *(format_row(row, group_widths) for row in group_rows),
            "",
            f"Pooled StDev = {pooled_std_dev:.2f}",
            "",
            f"{conclusion_heading(1 - self.significance_level)}: "
            + conclusion(self.p_value, self.significance_level, "at least one population mean differs"),
        ))

    def mean_interval_plot(self, ax: Axes | None = None) -> Axes:
        """Plot individual confidence intervals for group means using pooled StDev."""
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))

        critical_value = stats.t.ppf(
            1 - self.significance_level / 2, self.df_error
        )
        means = [group.mean for group in self.groups]
        margins = [
            critical_value * np.sqrt(self.ms_error / group.n)
            for group in self.groups
        ]
        positions = np.arange(len(self.groups))[::-1]
        ax.errorbar(
            means,
            positions,
            xerr=margins,
            fmt="o",
            color="#345b9a",
            capsize=3,
        )
        ax.set_yticks(positions)
        ax.set_yticklabels([str(group.group) for group in self.groups])
        ax.set_title(
            f"Individual {(1 - self.significance_level) * 100:g}% CIs For Mean "
            "Based on Pooled StDev"
        )
        ax.set_xlabel(self.response_name)
        ax.grid(axis="x", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        return ax


@dataclass(frozen=True)
class RunsResult:
    runs: int
    n_above: int
    n_below: int
    statistic: float
    p_value: float
    significance_level: float = 0.05
    name: str = "Data"

    def __str__(self) -> str:
        return "\n".join((
            f"Runs Test: {self.name}", "",
            "Null hypothesis         Observations occur in random order",
            "Alternative hypothesis  Observations do not occur in random order",
            f"Runs = {self.runs}  Below median = {self.n_below}  Above median = {self.n_above}",
            f"Z = {self.statistic:.4f}  P-Value = {self.p_value:.4g}", "",
            f"{conclusion_heading(1 - self.significance_level)}: "
            + conclusion(self.p_value, self.significance_level, "the order is not random"),
        ))


@dataclass(frozen=True)
class RunChartResult:
    median: float
    runs_about_median: int
    expected_runs_about_median: float
    longest_run_about_median: int
    p_clustering: float | None
    p_mixtures: float | None
    runs_up_down: int
    expected_runs_up_down: float | None
    longest_run_up_down: int
    p_trends: float | None
    p_oscillation: float | None


@dataclass(frozen=True)
class AndersonResult:
    statistic: float
    critical_values: tuple[float, ...]
    significance_levels: tuple[float, ...]
    significance_level: float = 0.05
    name: str = "Data"

    def __str__(self) -> str:
        matches = [critical for level, critical in zip(self.significance_levels, self.critical_values)
                   if np.isclose(level / 100, self.significance_level, rtol=0, atol=1e-12)]
        if matches:
            critical = matches[0]
            evidence = "sufficient" if self.statistic >= critical else "insufficient"
            result = f"There is {evidence} evidence to conclude that the population is not normally distributed."
            critical_text = f"{critical:.4f}"
        else:
            critical_text = "N/A"
            result = "Conclusion unavailable because the selected critical value is unavailable."
        return "\n".join((
            f"Anderson-Darling Normality Test: {self.name}", "",
            "Null hypothesis         The population is normally distributed",
            "Alternative hypothesis  The population is not normally distributed",
            f"AD = {self.statistic:.4f}  Critical value = {critical_text}", "",
            "Critical values by significance level",
            *(f"{level:g}%: {value:.4f}"
              for level, value in zip(self.significance_levels, self.critical_values)),
            "",
            f"{conclusion_heading(1 - self.significance_level)}: {result}",
        ))


@dataclass(frozen=True)
class CapabilityPerformance:
    ppm_below_lsl: float | None
    ppm_above_usl: float | None
    ppm_total: float


@dataclass(frozen=True)
class CapabilityResult:
    lsl: float | None
    usl: float | None
    n: int
    mean: float
    std_within: float
    std_overall: float
    cp: float | None
    cpl: float | None
    cpu: float | None
    cpk: float
    pp: float | None
    ppl: float | None
    ppu: float | None
    ppk: float
    observed: CapabilityPerformance
    expected_within: CapabilityPerformance
    expected_overall: CapabilityPerformance


@dataclass(frozen=True)
class SigmaResult:
    dpo: float
    dpmo: float
    z_lt: float
    z_st: float


def sigma_level(
    dpo: float | None = None,
    *,
    defects: int | None = None,
    opportunities_per_unit: int | None = None,
    units: int | None = None,
) -> SigmaResult:
    """Convert a defect probability to long- and short-term sigma levels."""
    counts = (defects, opportunities_per_unit, units)
    if dpo is not None:
        if any(value is not None for value in counts):
            raise ValueError("provide either dpo or defects, opportunities_per_unit and units")
        if isinstance(dpo, bool) or not isinstance(dpo, Real) or not isfinite(dpo) or not 0 <= dpo <= 1:
            raise ValueError("dpo must be a finite number between 0 and 1")
        probability = float(dpo)
    else:
        if any(value is None for value in counts):
            raise ValueError("provide either dpo or defects, opportunities_per_unit and units")
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in counts):
            raise ValueError("defects, opportunities_per_unit and units must be integers")
        if defects is None or opportunities_per_unit is None or units is None:
            raise ValueError("defects, opportunities_per_unit and units are required")
        if defects < 0 or opportunities_per_unit <= 0 or units <= 0:
            raise ValueError("defects must be non-negative and opportunities_per_unit and units must be positive")
        total = opportunities_per_unit * units
        if defects > total:
            raise ValueError("defects cannot exceed the total number of opportunities")
        probability = defects / total
    z_lt = float(stats.norm.isf(probability))
    return SigmaResult(probability, probability * 1_000_000, z_lt, z_lt + 1.5)


def _group_indices(groups: Iterable[str | Real], size: int) -> dict[str | Real, list[int]]:
    group_values = list(groups)
    if len(group_values) != size:
        raise ValueError("groups must have the same length as the data")
    grouped: dict[str | Real, list[int]] = {}
    for index, group in enumerate(group_values):
        if not (
            isinstance(group, str) and group.strip()
            or isinstance(group, Real) and not isinstance(group, bool) and isfinite(group)
        ):
            raise ValueError("groups must contain non-empty strings or finite numbers")
        grouped.setdefault(group, []).append(index)
    return grouped


class Analysis:
    """Analyze a one-dimensional sequence of finite observations."""

    def __init__(self, data: Iterable[float]):
        values = np.asarray(list(data), dtype=float)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("data must be a non-empty one-dimensional sequence")
        if not np.isfinite(values).all():
            raise ValueError("data must contain only finite numbers")
        self._data = values.copy()
        self._name = "Data"

    @classmethod
    def from_excel(
        cls, path: str | PathLike[str], column: str, *, sheet_name: str | int = 0
    ) -> "Analysis":
        """Load a numeric column from an Excel worksheet in its original order."""
        frame = pd.read_excel(path, sheet_name=sheet_name, keep_default_na=False, na_values=[""])
        if column not in frame.columns:
            raise ValueError(f"column {column!r} not found in Excel worksheet")
        values = pd.to_numeric(frame[column].dropna(), errors="raise")
        analysis = cls(values)
        analysis._name = column
        return analysis

    def _require(self, minimum: int, nonconstant: bool = False) -> None:
        if self._data.size < minimum:
            raise ValueError(f"at least {minimum} observations are required")
        if nonconstant and np.ptp(self._data) == 0:
            raise ValueError("data must not be constant")

    def descriptive_statistics(self) -> DescriptiveResult:
        self._require(2)
        d = self._data
        constant = np.ptp(d) == 0
        return DescriptiveResult(
            n=int(d.size),
            mean=float(np.mean(d)),
            median=float(np.median(d)),
            std_dev=float(np.std(d, ddof=1)),
            minimum=float(np.min(d)),
            maximum=float(np.max(d)),
            q1=float(np.percentile(d, 25)),
            q3=float(np.percentile(d, 75)),
            p10=float(np.percentile(d, 10)),
            p50=float(np.percentile(d, 50)),
            p90=float(np.percentile(d, 90)),
            skewness=float("nan") if constant else float(stats.skew(d)),
            kurtosis=float("nan") if constant else float(stats.kurtosis(d)),
        )

    def run_test(self, *, significance_level: float = 0.05) -> RunsResult:
        significance_level = _validate_significance_level(significance_level)
        median = np.median(self._data)
        values = self._data[self._data != median]
        above = values > median
        n_above = int(np.sum(above))
        n_below = int(values.size - n_above)
        if n_above == 0 or n_below == 0 or values.size < 3:
            raise ValueError("run test requires at least three non-median observations on both sides")
        runs = int(1 + np.count_nonzero(above[1:] != above[:-1]))
        z, p_value = runstest_1samp(values, cutoff=median)
        return RunsResult(runs, n_above, n_below, float(z), float(p_value), significance_level, self._name)

    def run_chart_statistics(self) -> RunChartResult:
        """Return run-chart statistics for individual observations."""
        values = self._data
        n = len(values)
        median = float(np.median(values))
        above = values > median
        lengths = np.diff(np.r_[0, np.flatnonzero(above[1:] != above[:-1]) + 1, n])
        runs = len(lengths)
        m = int(above.sum())
        below = n - m
        expected = 1 + 2 * m * below / n
        variance = 2 * m * below * (2 * m * below - n) / (n**2 * (n - 1)) if n > 1 else 0
        p_clustering = p_mixtures = None
        if variance > 0:
            z = (runs - expected) / np.sqrt(variance)
            p_clustering = float(stats.norm.cdf(z))
            p_mixtures = float(stats.norm.sf(z))

        directions = np.diff(values) > 0
        direction_lengths = np.diff(
            np.r_[0, np.flatnonzero(directions[1:] != directions[:-1]) + 1, len(directions)]
        ) if directions.size else np.array([], dtype=int)
        runs_up_down = len(direction_lengths)
        if runs_up_down:
            direction_lengths[0] += 1
        longest_up_down = int(direction_lengths.max()) if runs_up_down else 0
        expected_up_down = (2 * n - 1) / 3 if n >= 3 else None
        p_trends = p_oscillation = None
        if expected_up_down is not None:
            z = (runs_up_down - expected_up_down) / np.sqrt((16 * n - 29) / 90)
            p_trends = float(stats.norm.cdf(z))
            p_oscillation = float(stats.norm.sf(z))
        return RunChartResult(
            median, runs, float(expected), int(lengths.max()), p_clustering, p_mixtures,
            runs_up_down, expected_up_down, longest_up_down, p_trends, p_oscillation,
        )

    def one_proportion_test(
        self,
        hypothesized_proportion: float | None = None,
        *,
        event: int = 1,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        name: str | None = None,
    ) -> OneProportionResult:
        """Estimate or test a proportion in binary 0/1 observations."""
        if isinstance(event, bool) or not isinstance(event, Integral) or event not in (0, 1):
            raise ValueError("event must be 0 or 1")
        if not np.all((self._data == 0) | (self._data == 1)):
            raise ValueError("one-proportion data must contain only 0 and 1")
        return one_proportion_test(
            int(np.count_nonzero(self._data == event)), len(self._data), hypothesized_proportion,
            alternative=alternative, confidence_level=confidence_level,
            name=name if name is not None else f"{self._name} (event = {event})",
        )

    def two_proportion_test(
        self,
        sample2: Iterable[float],
        *,
        event: int = 1,
        hypothesized_difference: float = 0.0,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        pooled: bool = False,
        name1: str | None = None,
        name2: str = "Sample 2",
    ) -> TwoProportionResult:
        """Compare event proportions in two independent binary 0/1 samples."""
        other = Analysis(sample2)
        if isinstance(event, bool) or not isinstance(event, Integral) or event not in (0, 1):
            raise ValueError("event must be 0 or 1")
        if any(not np.all((data == 0) | (data == 1)) for data in (self._data, other._data)):
            raise ValueError("two-proportion data must contain only 0 and 1")
        return two_proportion_test(
            int(np.count_nonzero(self._data == event)), len(self._data),
            int(np.count_nonzero(other._data == event)), len(other._data),
            hypothesized_difference=hypothesized_difference, alternative=alternative,
            confidence_level=confidence_level, pooled=pooled,
            name1=self._name if name1 is None else name1, name2=name2,
        )

    def one_sample_sign_test(
        self,
        hypothesized_median: float,
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        name: str | None = None,
    ) -> OneSampleSignResult:
        """Test a population median using the signs of independent observations."""
        if (isinstance(hypothesized_median, bool) or not isinstance(hypothesized_median, Real)
                or not isfinite(hypothesized_median)):
            raise ValueError("hypothesized_median must be a finite number")
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if name is not None and (not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name):
            raise ValueError("name must be a non-empty single-line string")
        return calculate_one_sample_sign(
            self._data, float(hypothesized_median), alternative, float(confidence_level),
            self._name if name is None else name,
        )

    def one_sample_t_test(
        self,
        hypothesized_mean: float,
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        name: str | None = None,
    ) -> OneSampleTResult:
        """Test the population mean and calculate its confidence interval."""
        self._require(2, nonconstant=True)
        if (isinstance(hypothesized_mean, bool) or not isinstance(hypothesized_mean, Real)
                or not isfinite(hypothesized_mean)):
            raise ValueError("hypothesized_mean must be a finite number")
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if name is not None and (not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name):
            raise ValueError("name must be a non-empty single-line string")
        n = int(self._data.size)
        mean = float(np.mean(self._data))
        std_dev = float(np.std(self._data, ddof=1))
        standard_error = std_dev / np.sqrt(n)
        if not isfinite(standard_error) or standard_error <= 0 or not isfinite(mean):
            raise ValueError("sample mean and standard error must be finite, and standard error must be positive")
        result = stats.ttest_1samp(self._data, hypothesized_mean, alternative=alternative)
        interval = result.confidence_interval(confidence_level=confidence_level)
        return OneSampleTResult(
            n, mean, std_dev, float(standard_error), float(hypothesized_mean),
            alternative, float(confidence_level), (float(interval.low), float(interval.high)),
            float(result.statistic), n - 1, float(result.pvalue), self._name if name is None else name,
        )

    def one_variance_test(
        self,
        hypothesized_std_dev: float,
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        name: str | None = None,
    ) -> OneVarianceResult:
        """Test a population standard deviation with Bonett and chi-square methods."""
        self._require(2)
        if (
            isinstance(hypothesized_std_dev, bool)
            or not isinstance(hypothesized_std_dev, Real)
            or not isfinite(hypothesized_std_dev)
            or hypothesized_std_dev <= 0
        ):
            raise ValueError("hypothesized_std_dev must be a finite positive number")
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (
            isinstance(confidence_level, bool)
            or not isinstance(confidence_level, Real)
            or not isfinite(confidence_level)
            or not 0 < confidence_level < 1
        ):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if name is not None and (
            not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name
        ):
            raise ValueError("name must be a non-empty single-line string")

        n = int(self._data.size)
        degrees_of_freedom = n - 1
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            std_dev = float(np.std(self._data, ddof=1))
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
        trimmed_mean = float(stats.trim_mean(self._data, trim_proportion))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            standardized_fourth_moment = float(
                np.sum(np.power((self._data - trimmed_mean) / std_dev, 4))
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
            name=self._name if name is None else name,
            bonett_confidence_interval=bonett_confidence_interval,
            bonett_p_value=bonett_p_value,
        )

    def two_variance_test(
        self,
        other_data: Iterable[float],
        *,
        hypothesized_ratio: float = 1.0,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        normal: bool | None = None,
        name1: str | None = None,
        name2: str = "Data 2",
    ) -> TwoVarianceResult:
        """Compare independent variances with F, Bonett and Levene tests by default."""
        self._require(2)
        other = Analysis(other_data)
        other._require(2)
        if (isinstance(hypothesized_ratio, bool) or not isinstance(hypothesized_ratio, Real)
                or not isfinite(hypothesized_ratio) or hypothesized_ratio <= 0):
            raise ValueError("hypothesized_ratio must be a finite positive number")
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if normal is not None and not isinstance(normal, bool):
            raise ValueError("normal must be a boolean or None")
        for value, label in ((name1, "name1"), (name2, "name2")):
            if value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            ):
                raise ValueError(f"{label} must be a non-empty single-line string")
        return calculate_two_variance(
            self._data, other._data, name1=self._name if name1 is None else name1,
            name2=name2, hypothesized_ratio=float(hypothesized_ratio),
            alternative=alternative, confidence_level=float(confidence_level), normal=normal,
        )

    def linear_regression(
        self,
        predictor: Iterable[float],
        *,
        response_name: str | None = None,
        predictor_name: str = "Predictor",
        confidence_level: float = 0.95,
        degree: Literal[1, 2, 3] = 1,
    ) -> LinearRegressionResult:
        """Fit a linear, quadratic or cubic regression to paired observations."""
        if isinstance(degree, bool) or not isinstance(degree, Integral) or degree not in (1, 2, 3):
            raise ValueError("degree must be 1, 2, or 3")
        self._require(degree + 2)
        predictor_data = Analysis(predictor)._data
        if len(predictor_data) != self._data.size:
            raise ValueError("response and predictor must have the same number of observations")
        for value, label in ((response_name, "response_name"), (predictor_name, "predictor_name")):
            if (value is None and label == "predictor_name") or (value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            )):
                raise ValueError(f"{label} must be a non-empty single-line string")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if degree != 1:
            return calculate_polynomial_regression(
                self._data, predictor_data, self._name if response_name is None else response_name,
                predictor_name, float(confidence_level), degree=int(degree),
            )
        return calculate_linear_regression(
            self._data, predictor_data, self._name if response_name is None else response_name,
            predictor_name, float(confidence_level),
        )

    def correlation_analysis(
        self,
        other_data: Iterable[float] | Mapping[str, Iterable[float]],
        *,
        method: Literal["pearson", "spearman"] = "pearson",
        confidence_level: float = 0.95,
        name1: str | None = None,
        name2: str | None = None,
    ) -> CorrelationResult:
        """Analyze pairwise correlations among two or more aligned variables."""
        self._require(3)
        if method not in ("pearson", "spearman"):
            raise ValueError("method must be 'pearson' or 'spearman'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if isinstance(other_data, Mapping):
            if name2 is not None:
                raise ValueError("name2 cannot be used when other_data is a mapping")
            other_variables = list(other_data.items())
            if not other_variables:
                raise ValueError("other_data must contain at least one variable")
        else:
            other_variables = [("Data 2" if name2 is None else name2, other_data)]
        variables = [(self._name if name1 is None else name1, self._data)]
        for label, data in other_variables:
            variables.append((label, Analysis(data)._data))
        names = [label for label, _ in variables]
        if any(not isinstance(label, str) or not label.strip() or "\n" in label or "\r" in label
               for label in names):
            raise ValueError("variable names must be non-empty single-line strings")
        if len(set(names)) != len(names):
            raise ValueError("variable names must be distinct")
        for label, data in variables:
            if len(data) != self._data.size:
                raise ValueError("paired variables must have the same number of observations")
            if np.all(data == data[0]):
                raise ValueError(f"variable {label!r} must not be constant")
        return calculate_correlation(variables, method, float(confidence_level))

    def mann_whitney_test(
        self,
        other_data: Iterable[float],
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        name1: str | None = None,
        name2: str = "Data 2",
    ) -> MannWhitneyResult:
        """Compare two independent samples using the Mann-Whitney rank test."""
        self._require(2)
        other = Analysis(other_data)
        other._require(2)
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        for value, label in ((name1, "name1"), (name2, "name2")):
            if (value is None and label == "name2") or (value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            )):
                raise ValueError(f"{label} must be a non-empty single-line string")
        return calculate_mann_whitney(
            self._data, other._data, alternative=alternative,
            confidence_level=float(confidence_level),
            name1=self._name if name1 is None else name1, name2=name2,
        )

    def two_sample_t_test(
        self,
        other_data: Iterable[float],
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        equal_var: bool = False,
        name1: str | None = None,
        name2: str = "Data 2",
    ) -> TwoSampleTResult:
        """Compare two independent population means with a t-test."""
        self._require(2)
        other = Analysis(other_data)
        other._require(2)
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if not isinstance(equal_var, bool):
            raise ValueError("equal_var must be a boolean")
        for value, label in ((name1, "name1"), (name2, "name2")):
            if value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            ):
                raise ValueError(f"{label} must be a non-empty single-line string")

        n1, n2 = int(self._data.size), int(other._data.size)
        mean1, mean2 = float(np.mean(self._data)), float(np.mean(other._data))
        std_dev1 = float(np.std(self._data, ddof=1))
        std_dev2 = float(np.std(other._data, ddof=1))
        mean_difference = mean1 - mean2
        if equal_var:
            degrees_of_freedom = float(n1 + n2 - 2)
            pooled_variance = (
                (n1 - 1) * std_dev1**2 + (n2 - 1) * std_dev2**2
            ) / degrees_of_freedom
            standard_error = float(np.sqrt(pooled_variance * (1 / n1 + 1 / n2)))
            if not isfinite(standard_error) or standard_error <= 0:
                raise ValueError("standard error must be finite and positive")
        else:
            variance1, variance2 = std_dev1**2 / n1, std_dev2**2 / n2
            standard_error = float(np.sqrt(variance1 + variance2))
            if not isfinite(standard_error) or standard_error <= 0:
                raise ValueError("standard error must be finite and positive")
            degrees_of_freedom = float(
                (variance1 + variance2) ** 2
                / (variance1**2 / (n1 - 1) + variance2**2 / (n2 - 1))
            )
        if (
            not isfinite(mean_difference)
            or not isfinite(standard_error)
            or standard_error <= 0
            or not isfinite(degrees_of_freedom)
        ):
            raise ValueError("sample means and standard error must be finite, and standard error must be positive")

        statistic = mean_difference / standard_error
        if alternative == "two-sided":
            p_value = 2 * stats.t.sf(abs(statistic), degrees_of_freedom)
            critical_value = stats.t.ppf((1 + confidence_level) / 2, degrees_of_freedom)
            margin = float(critical_value * standard_error)
            confidence_interval = (mean_difference - margin, mean_difference + margin)
        elif alternative == "greater":
            p_value = stats.t.sf(statistic, degrees_of_freedom)
            critical_value = stats.t.ppf(confidence_level, degrees_of_freedom)
            confidence_interval = (
                float(mean_difference - critical_value * standard_error),
                float("inf"),
            )
        else:
            p_value = stats.t.cdf(statistic, degrees_of_freedom)
            critical_value = stats.t.ppf(confidence_level, degrees_of_freedom)
            confidence_interval = (
                float("-inf"),
                float(mean_difference + critical_value * standard_error),
            )
        if not isfinite(statistic) or not isfinite(p_value):
            raise ValueError("test statistic and p-value must be finite")
        return TwoSampleTResult(
            n1=n1,
            n2=n2,
            mean1=mean1,
            mean2=mean2,
            std_dev1=std_dev1,
            std_dev2=std_dev2,
            mean_difference=mean_difference,
            standard_error=standard_error,
            alternative=alternative,
            confidence_level=float(confidence_level),
            confidence_interval=confidence_interval,
            statistic=float(statistic),
            degrees_of_freedom=degrees_of_freedom,
            p_value=float(p_value),
            equal_var=equal_var,
            name1=self._name if name1 is None else name1,
            name2=name2,
        )

    def paired_t_test(
        self,
        other_data: Iterable[float],
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        confidence_level: float = 0.95,
        name1: str | None = None,
        name2: str = "Data 2",
    ) -> PairedTResult:
        """Compare paired population means using their within-pair differences."""
        self._require(2)
        other = Analysis(other_data)
        other._require(2)
        if self._data.size != other._data.size:
            raise ValueError("paired samples must have the same number of observations")
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        for value, label in ((name1, "name1"), (name2, "name2")):
            if value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            ):
                raise ValueError(f"{label} must be a non-empty single-line string")

        with np.errstate(over="ignore", invalid="ignore"):
            differences = self._data - other._data
            mean1 = float(np.mean(self._data))
            mean2 = float(np.mean(other._data))
            mean_difference = float(np.mean(differences))
            std_dev1 = float(np.std(self._data, ddof=1))
            std_dev2 = float(np.std(other._data, ddof=1))
            std_dev_difference = float(np.std(differences, ddof=1))
            standard_error = std_dev_difference / np.sqrt(self._data.size)
        if not np.isfinite(differences).all():
            raise ValueError("paired differences must be finite")
        if (
            not isfinite(mean1)
            or not isfinite(mean2)
            or not isfinite(mean_difference)
            or not isfinite(std_dev1)
            or not isfinite(std_dev2)
            or not isfinite(standard_error)
            or standard_error <= 0
        ):
            raise ValueError("paired differences must have finite means and a positive standard error")

        result = stats.ttest_rel(self._data, other._data, alternative=alternative)
        interval = result.confidence_interval(confidence_level=confidence_level)
        if not isfinite(result.statistic) or not isfinite(result.pvalue):
            raise ValueError("test statistic and p-value must be finite")
        return PairedTResult(
            n=int(self._data.size),
            mean1=mean1,
            mean2=mean2,
            std_dev1=std_dev1,
            std_dev2=std_dev2,
            mean_difference=mean_difference,
            std_dev_difference=std_dev_difference,
            standard_error=float(standard_error),
            alternative=alternative,
            confidence_level=float(confidence_level),
            confidence_interval=(float(interval.low), float(interval.high)),
            statistic=float(result.statistic),
            degrees_of_freedom=int(self._data.size - 1),
            p_value=float(result.pvalue),
            name1=self._name if name1 is None else name1,
            name2=name2,
        )

    def test_equal_variances(
        self,
        groups: Iterable[str | Real],
        *,
        group_name: str = "Group",
        name: str | None = None,
        confidence_level: float = 0.95,
    ) -> EqualVariancesResult:
        """Compare variances of two or more independent continuous groups."""
        grouped = _group_indices(groups, self._data.size)
        if len(grouped) < 2:
            raise ValueError("test for equal variances requires at least two groups")
        for value, label in ((group_name, "group_name"), (name, "name")):
            if value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            ):
                raise ValueError(f"{label} must be a non-empty single-line string")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        samples = [self._data[indices] for indices in grouped.values()]
        if any(len(sample) < 2 for sample in samples):
            raise ValueError("each group must contain at least two observations")
        std_devs = [float(np.std(sample, ddof=1)) for sample in samples]
        if any(not isfinite(s) or s <= 0 or not isfinite(s * s) for s in std_devs):
            raise ValueError("each group must have positive finite variance")
        alpha = 1 - float(confidence_level)
        group_count = len(samples)
        if group_count == 2:
            pair_result = calculate_two_variance(
                samples[0], samples[1], name1="Group 1", name2="Group 2",
                hypothesized_ratio=1.0, alternative="two-sided",
                confidence_level=float(confidence_level), normal=None,
            )
            f_test, bonett, _ = pair_result.methods
            if bonett.p_value is None:
                raise ValueError(bonett.unavailable_reason)
            if f_test.p_value is None:
                raise ValueError("F-test p-value is unavailable")
            comparison_p = bonett.p_value
            intervals: list[tuple[float, float] | None] = [None, None]
            normal_test = EqualVarianceTest("F", f_test.statistic, f_test.p_value, f_test.df1, f_test.df2)
        else:
            comparison_p, comparison_intervals = multiple_comparisons(samples, alpha)
            intervals = list(comparison_intervals)
            bartlett = stats.bartlett(*samples)
            normal_test = EqualVarianceTest(
                "Bartlett", float(bartlett.statistic), float(bartlett.pvalue), group_count - 1, None
            )
        deviations = [np.abs(sample - np.median(sample)) for sample in samples]
        within = sum(float(np.sum((dev - np.mean(dev)) ** 2)) for dev in deviations)
        if not isfinite(within) or within <= 0:
            raise ValueError("Levene test requires positive finite within-group deviation variation")
        levene = stats.levene(*samples, center="median")
        if not all(isfinite(x) for x in (
            float(levene.statistic), float(levene.pvalue),
            normal_test.statistic if normal_test.statistic is not None else float("nan"),
            normal_test.p_value,
        )):
            raise ValueError("Levene and normal-theory test results must be finite")
        group_confidence = 1 - alpha / group_count
        if group_confidence >= 1:
            raise ValueError("Bonferroni confidence level is outside the numerical range")
        summaries = []
        for (label, _), sample, std_dev, interval in zip(
            grouped.items(), samples, std_devs, intervals
        ):
            result = Analysis(sample).one_variance_test(1, confidence_level=group_confidence)
            summaries.append(EqualVarianceGroup(
                label, len(sample), std_dev, result.bonett_confidence_interval, interval
            ))
        return EqualVariancesResult(
            self._name if name is None else name, group_name, float(confidence_level),
            tuple(summaries), (
                EqualVarianceTest("Multiple comparisons", None, comparison_p, None, None),
                EqualVarianceTest(
                    "Levene", float(levene.statistic), float(levene.pvalue),
                    group_count - 1, int(self._data.size) - group_count,
                ),
                normal_test,
            ),
        )

    def moods_median_test(
        self,
        groups: Iterable[str | Real],
        *,
        group_name: str = "Group",
        name: str | None = None,
        confidence_level: float = 0.95,
        ties: Literal["below", "above"] = "below",
    ) -> MoodMedianResult:
        """Compare medians of independent groups using Mood's median test."""
        grouped = _group_indices(groups, self._data.size)
        if len(grouped) < 2:
            raise ValueError("Mood's median test requires at least two groups")
        for value, label in ((group_name, "group_name"), (name, "name")):
            if value is not None and (
                not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value
            ):
                raise ValueError(f"{label} must be a non-empty single-line string")
        if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
                or not isfinite(confidence_level) or not 0 < confidence_level < 1):
            raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
        if ties not in ("below", "above"):
            raise ValueError("ties must be 'below' or 'above'")
        samples = [self._data[indices] for indices in grouped.values()]
        if any(len(sample) < 2 for sample in samples):
            raise ValueError("each group must contain at least two observations")
        return calculate_moods_median(
            samples, list(grouped), name=self._name if name is None else name,
            group_name=group_name, confidence_level=float(confidence_level), ties=ties,
        )

    def one_way_anova(
        self,
        groups: Iterable[str | Real],
        *,
        group_name: str = "Group",
        name: str | None = None,
        significance_level: float = 0.05,
    ) -> OneWayAnovaResult:
        """Compare means across independent groups using one-way ANOVA."""
        grouped = _group_indices(groups, self._data.size)
        if len(grouped) < 2:
            raise ValueError("one-way ANOVA requires at least two groups")
        if not isinstance(group_name, str) or not group_name.strip() or "\n" in group_name or "\r" in group_name:
            raise ValueError("group_name must be a non-empty single-line string")
        if name is not None and (
            not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name
        ):
            raise ValueError("name must be a non-empty single-line string")
        if (isinstance(significance_level, bool) or not isinstance(significance_level, Real)
                or not isfinite(significance_level) or not 0 < significance_level < 1):
            raise ValueError("significance_level must be a finite number between 0 and 1, exclusive")

        n = int(self._data.size)
        group_count = len(grouped)
        df_factor = group_count - 1
        df_error = n - group_count
        if df_error <= 0:
            raise ValueError("one-way ANOVA requires at least one residual degree of freedom")

        with np.errstate(over="ignore", invalid="ignore"):
            grand_mean = float(np.mean(self._data))
            ss_factor = 0.0
            ss_error = 0.0
            summaries = []
            for label, indices in grouped.items():
                sample = self._data[indices]
                sample_n = int(sample.size)
                mean = float(np.mean(sample))
                centered = sample - mean
                ss_error += float(np.sum(centered**2))
                ss_factor += sample_n * (mean - grand_mean) ** 2
                if sample_n > 1:
                    std_dev = float(np.std(sample, ddof=1))
                    standard_error = std_dev / np.sqrt(sample_n)
                else:
                    std_dev = standard_error = None
                summaries.append(
                    AnovaGroupResult(label, sample_n, mean, std_dev, standard_error)
                )
            ss_total = ss_factor + ss_error
            ms_factor = ss_factor / df_factor
            ms_error = ss_error / df_error
        if not all(isfinite(value) for value in (
            grand_mean, ss_factor, ss_error, ss_total, ms_factor, ms_error,
        )):
            raise ValueError("ANOVA statistics must be finite")
        if ms_error <= 0:
            raise ValueError("within-group variation must be positive")
        f_statistic = ms_factor / ms_error
        if not isfinite(f_statistic):
            raise ValueError("ANOVA F statistic must be finite")
        p_value = float(stats.f.sf(f_statistic, df_factor, df_error))
        if not isfinite(p_value):
            raise ValueError("ANOVA p-value must be finite")
        return OneWayAnovaResult(
            response_name=self._name if name is None else name,
            group_name=group_name,
            groups=tuple(summaries),
            df_factor=df_factor,
            ss_factor=ss_factor,
            ms_factor=ms_factor,
            df_error=df_error,
            ss_error=ss_error,
            ms_error=ms_error,
            f_statistic=f_statistic,
            p_value=p_value,
            df_total=n - 1,
            ss_total=ss_total,
            significance_level=float(significance_level),
        )

    def shapiro_test(self, *, significance_level: float = 0.05) -> ShapiroResult:
        significance_level = _validate_significance_level(significance_level)
        self._require(3, nonconstant=True)
        result = stats.shapiro(self._data)
        return ShapiroResult(float(result.statistic), float(result.pvalue), significance_level, self._name)

    def anderson_test(self, *, significance_level: float = 0.05) -> AndersonResult:
        significance_level = _validate_significance_level(significance_level)
        self._require(5, nonconstant=True)
        if _ANDERSON_SUPPORTS_METHOD:
            result = stats.anderson(self._data, dist="norm", method="interpolate")
            n = self._data.size
            correction = 1 + 0.75 / n + 2.25 / n**2
            critical_values = tuple(
                float(value) for value in np.round(
                    np.asarray(_ANDERSON_NORMAL_ASYMPTOTIC_CRITICAL_VALUES) / correction,
                    3,
                )
            )
            significance_levels = _ANDERSON_NORMAL_SIGNIFICANCE_LEVELS
        else:
            result = stats.anderson(self._data, dist="norm")
            critical_values = tuple(float(value) for value in result.critical_values)
            significance_levels = tuple(float(value) for value in result.significance_level)
        if not any(np.isclose(level / 100, significance_level, rtol=0, atol=1e-12)
                   for level in significance_levels):
            raise ValueError("Anderson-Darling significance_level must be one of 0.15, 0.10, 0.05, 0.025, or 0.01")
        return AndersonResult(
            float(result.statistic),
            critical_values,
            significance_levels,
            significance_level,
            self._name,
        )

    def capability(self, lsl: float | None = None, usl: float | None = None) -> CapabilityResult:
        """Calculate normal capability indices for individual observations."""
        self._require(2, nonconstant=True)
        if lsl is None and usl is None:
            raise ValueError("at least one specification limit is required")
        if any(limit is not None and not np.isfinite(limit) for limit in (lsl, usl)):
            raise ValueError("specification limits must be finite")
        if lsl is not None and usl is not None and lsl >= usl:
            raise ValueError("lsl must be less than usl")

        mean = float(np.mean(self._data))
        std_overall = float(np.std(self._data, ddof=1))
        std_within = float(np.mean(np.abs(np.diff(self._data))) / 1.128)

        def indices(sigma: float) -> tuple[float | None, float | None, float | None, float]:
            lower = float((mean - lsl) / (3 * sigma)) if lsl is not None else None
            upper = float((usl - mean) / (3 * sigma)) if usl is not None else None
            spread = float((usl - lsl) / (6 * sigma)) if lsl is not None and usl is not None else None
            available = [value for value in (lower, upper) if value is not None]
            return spread, lower, upper, min(available)

        def performance(below: float | None, above: float | None) -> CapabilityPerformance:
            return CapabilityPerformance(below, above, (below or 0.0) + (above or 0.0))

        def expected(sigma: float) -> CapabilityPerformance:
            below = float(stats.norm.cdf(lsl, loc=mean, scale=sigma) * 1_000_000) if lsl is not None else None
            above = float(stats.norm.sf(usl, loc=mean, scale=sigma) * 1_000_000) if usl is not None else None
            return performance(below, above)

        cp, cpl, cpu, cpk = indices(std_within)
        pp, ppl, ppu, ppk = indices(std_overall)
        below = float(np.mean(self._data < lsl) * 1_000_000) if lsl is not None else None
        above = float(np.mean(self._data > usl) * 1_000_000) if usl is not None else None
        return CapabilityResult(
            float(lsl) if lsl is not None else None,
            float(usl) if usl is not None else None,
            int(self._data.size), mean, std_within, std_overall,
            cp, cpl, cpu, cpk, pp, ppl, ppu, ppk,
            performance(below, above), expected(std_within), expected(std_overall),
        )

    def capability_analysis_normal(
        self, lsl: float | None = None, usl: float | None = None, *,
        name: str | None = None, bins: int | Literal["auto"] = "auto",
    ) -> Figure:
        """Plot normal capability analysis for individual observations."""
        if bins != "auto" and (isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 1):
            raise ValueError("bins must be 'auto' or a positive integer")
        result = self.capability(lsl=lsl, usl=usl)
        figure = plt.figure(figsize=(12, 8), layout="constrained")
        grid = figure.add_gridspec(2, 3, width_ratios=(1.35, 2.8, 1.35), height_ratios=(3, 0.9))
        process = figure.add_subplot(grid[0, 0])
        ax = figure.add_subplot(grid[0, 1])
        capability = figure.add_subplot(grid[0, 2])
        performance_grid = grid[1, :].subgridspec(1, 3)
        performance_axes = [figure.add_subplot(performance_grid[0, i]) for i in range(3)]
        title = f"Process Capability of {name}" if name else "Process Capability"
        figure.suptitle(title, fontsize=16)
        ax.hist(self._data, bins=bins, density=True, color="#b8bec7", edgecolor="#555555")
        limits = [limit for limit in (result.lsl, result.usl) if limit is not None]
        lo = min(float(np.min(self._data)), result.mean - 4 * result.std_overall,
                 result.mean - 4 * result.std_within, *limits)
        hi = max(float(np.max(self._data)), result.mean + 4 * result.std_overall,
                 result.mean + 4 * result.std_within, *limits)
        x = np.linspace(lo, hi, 500)
        ax.plot(x, stats.norm.pdf(x, result.mean, result.std_within), color="#b24542", label="Within")
        ax.plot(x, stats.norm.pdf(x, result.mean, result.std_overall), color="#333333",
                linestyle="--", label="Overall")
        for label, limit in (("LSL", result.lsl), ("USL", result.usl)):
            if limit is not None:
                ax.axvline(limit, color="#b24542", linestyle="--", linewidth=1.2)
                ax.text(limit, 1.01, label, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", color="#b24542", fontsize="small")
        ax.set(xlabel=name or "Value", ylabel="Density")
        ax.legend(fontsize="small", loc="upper right")

        def display(value: float | None, digits: int = 3) -> str:
            return "N/A" if value is None else f"{value:.{digits}f}"

        box = {"boxstyle": "square,pad=0.55", "facecolor": "white", "edgecolor": "#777777"}
        process.axis("off")
        process.text(
            0, 1,
            f"Process Data\n\nLSL             {display(result.lsl)}\nUSL             {display(result.usl)}\n"
            f"Sample N        {result.n}\nMean            {result.mean:.4f}\n"
            f"StDev (Within)  {result.std_within:.4f}\nStDev (Overall) {result.std_overall:.4f}",
            va="top", fontsize=9, fontfamily="monospace", bbox=box,
        )
        capability.axis("off")
        capability.text(
            0, 1,
            f"Potential (Within)\n\nCp   {display(result.cp)}\nCPL  {display(result.cpl)}\n"
            f"CPU  {display(result.cpu)}\nCpk  {result.cpk:.3f}\n\n"
            f"Overall Capability\n\nPp   {display(result.pp)}\nPPL  {display(result.ppl)}\n"
            f"PPU  {display(result.ppu)}\nPpk  {result.ppk:.3f}",
            va="top", fontsize=9, fontfamily="monospace", bbox=box,
        )
        for panel, label, item in zip(
            performance_axes,
            ("Observed Performance", "Expected Within", "Expected Overall"),
            (result.observed, result.expected_within, result.expected_overall),
        ):
            panel.axis("off")
            panel.text(
                0.05, 0.8,
                f"{label}\n\nPPM < LSL  {display(item.ppm_below_lsl, 2)}\n"
                f"PPM > USL  {display(item.ppm_above_usl, 2)}\nPPM Total  {display(item.ppm_total, 2)}",
                va="top", fontsize=9, fontfamily="monospace", bbox=box,
            )
        return figure

    def histogram(self, ax: Axes | None = None) -> Axes:
        if ax is None:
            _, ax = plt.subplots()
        ax.hist(self._data, bins="auto", edgecolor="black")
        ax.set(title="Histogram", xlabel="Value", ylabel="Frequency")
        return ax

    def boxplot(
        self, ax: Axes | None = None, *, name: str | None = None,
        groups: Iterable[str | Real] | None = None, group_name: str | None = None,
        reference_lines: Iterable[float] | None = None,
    ) -> Axes:
        """Plot quartiles and 1.5-IQR whiskers, optionally grouped by category."""
        reference_values = [] if reference_lines is None else list(reference_lines)
        if any(isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
               for value in reference_values):
            raise ValueError("reference lines must be finite numbers")
        if groups is None:
            samples = [self._data]
            labels = []
        else:
            grouped = _group_indices(groups, self._data.size)
            labels = [str(group) for group in grouped]
            samples = [self._data[indices] for indices in grouped.values()]

        statistics = []
        for sample in samples:
            q1, median, q3 = np.quantile(sample, [0.25, 0.5, 0.75], method="weibull")
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            inside = sample[(sample >= lower) & (sample <= upper)]
            outliers = sample[(sample < lower) | (sample > upper)]
            statistics.append({
                "q1": q1, "med": median, "q3": q3,
                "whislo": np.min(inside), "whishi": np.max(inside),
                "fliers": outliers,
            })
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        ax.bxp(
            statistics, showfliers=True, patch_artist=True, widths=0.3,
            boxprops={"facecolor": "#86add8", "edgecolor": "#333333"},
            medianprops={"color": "#333333"},
            whiskerprops={"color": "#333333"},
            capprops={"color": "#333333"},
            flierprops={"marker": "*", "markeredgecolor": "#333333", "markerfacecolor": "#333333"},
        )
        for value in reference_values:
            ax.axhline(value, color="#bd3d37", linestyle="--", linewidth=1.2, zorder=1)
        ax.set_xticks(np.arange(1, len(labels) + 1), labels)
        ax.set(title=f"Boxplot of {name}" if name else "Boxplot",
               ylabel=name or "Value", xlabel=group_name or "")
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        return ax

    def run_chart(self, ax: Axes | None = None) -> Axes:
        if ax is None:
            figure, ax = plt.subplots(figsize=(10, 6))
            figure.subplots_adjust(bottom=0.33)
        result = self.run_chart_statistics()
        ax.plot(
            np.arange(1, self._data.size + 1), self._data,
            marker="o", markersize=4, color="#345b9a", linewidth=1.2,
        )
        ax.axhline(result.median, color="#666666", linestyle="--", label=f"Median = {result.median:.4g}")
        ax.set(title="Run Chart", xlabel="Observation", ylabel="Value")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
        ax.legend()

        def display(value: float | None) -> str:
            return "N/A" if value is None else f"{value:.4f}"

        median_summary = (
            f"Runs about median: {result.runs_about_median}\n"
            f"Expected runs: {result.expected_runs_about_median:.4f}\n"
            f"Longest run: {result.longest_run_about_median}\n"
            f"P-value, clustering: {display(result.p_clustering)}\n"
            f"P-value, mixtures: {display(result.p_mixtures)}"
        )
        direction_summary = (
            f"Runs up or down: {result.runs_up_down}\n"
            f"Expected runs: {display(result.expected_runs_up_down)}\n"
            f"Longest run: {result.longest_run_up_down}\n"
            f"P-value, trends: {display(result.p_trends)}\n"
            f"P-value, oscillation: {display(result.p_oscillation)}"
        )
        for x, summary in ((0, median_summary), (0.53, direction_summary)):
            ax.text(x, -0.17, summary, transform=ax.transAxes, va="top", fontsize="small",
                    bbox={"boxstyle": "square,pad=0.4", "facecolor": "white", "edgecolor": "#999999"})
        if np.any(np.diff(self._data) == 0):
            ax.text(0, -0.44, "Ties can affect the up/down approximation.",
                    transform=ax.transAxes, va="top", fontsize="small")
        return ax

    def normality_test(self, ax: Axes | None = None, *, significance_level: float = 0.05) -> Axes:
        """Plot normality and, for five or more observations, the Anderson-Darling test."""
        significance_level = _validate_significance_level(significance_level)
        self._require(2, nonconstant=True)
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 6), layout="constrained")

        values = np.sort(self._data)
        n = values.size
        mean = float(np.mean(values))
        std_dev = float(np.std(values, ddof=1))
        probabilities = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
        quantiles = stats.norm.ppf(probabilities)
        ax.scatter(values, quantiles, s=30, color="#bd3d37", zorder=3, label="Observations")

        percent_ticks = np.array([0.1, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 99.9])
        tick_positions = stats.norm.ppf(percent_ticks / 100)
        z_min = min(float(tick_positions[1]), float(quantiles[0]) - 0.15)
        z_max = max(float(tick_positions[-2]), float(quantiles[-1]) + 0.15)
        z = np.linspace(z_min, z_max, 300)
        fitted = mean + std_dev * z
        ax.plot(fitted, z, color="#345b9a", linewidth=1.5, label="Normal fit")
        if n >= 3:
            margin = stats.norm.isf(significance_level / 2) * std_dev * np.sqrt(1 / n + z**2 / (2 * (n - 1)))
            ax.plot(fitted - margin, z, color="#345b9a", linewidth=1, linestyle="--",
                    label=f"Approx. {(1 - significance_level) * 100:g}% pointwise CI")
            ax.plot(fitted + margin, z, color="#345b9a", linewidth=1, linestyle="--")

        summary = f"N       {n}\nMean    {mean:.4g}\nStDev   {std_dev:.4g}"
        if n >= 5:
            statistic, p_value = normal_ad(values)
            summary += f"\nAD      {statistic:.4g}\nP-value {p_value:.4g}"
            evidence = "sufficient" if p_value <= significance_level else "insufficient"
            summary += (
                f"\n\nH0: normal distribution\nHa: not normal\nAlpha: {significance_level:g}"
                f"\n{conclusion_heading(1 - significance_level)}:\n{evidence} evidence\nof non-normality."
            )
        ax.text(
            1.02, 0.98, summary, transform=ax.transAxes, va="top",
            fontfamily="monospace", fontsize="small",
            bbox={"boxstyle": "square,pad=0.4", "facecolor": "white", "edgecolor": "#999999"},
        )
        ax.set_yticks(tick_positions, [f"{value:g}" for value in percent_ticks])
        ax.set_ylim(z_min, z_max)
        ax.set(title="Normal Probability Plot", xlabel="Value", ylabel="Percent")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
        ax.legend(loc="lower right", fontsize="small")
        return ax

