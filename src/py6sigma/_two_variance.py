"""Two-sample variance comparison calculations."""

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Literal

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit

from ._hypothesis import conclusion, conclusion_heading

Alternative = Literal["two-sided", "less", "greater"]


def _display_variance_method(method: str) -> str:
    if method in ("Levene", "Bonett"):
        return f"{method} (any continuous distribution)"
    if method in ("Bartlett", "F", "Chi-Square"):
        return f"{method} (normal)"
    return method


@dataclass(frozen=True)
class VarianceRatioMethod:
    name: str
    confidence_interval: tuple[float, float] | None
    statistic: float | None
    df1: int | None
    df2: int | None
    p_value: float | None
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class TwoVarianceResult:
    name1: str
    name2: str
    n1: int
    n2: int
    std_dev1: float
    std_dev2: float
    hypothesized_ratio: float
    alternative: Alternative
    confidence_level: float
    methods: tuple[VarianceRatioMethod, ...]

    @property
    def ratio(self) -> float:
        return self.std_dev1 / self.std_dev2

    def __str__(self) -> str:
        op = {"two-sided": "not =", "less": "<", "greater": ">"}[self.alternative]
        level = f"{100 * self.confidence_level:g}%"
        label = f"{level} CI" if self.alternative == "two-sided" else (
            f"{level} {'Lower' if self.alternative == 'greater' else 'Upper'} Bound"
        )

        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
            def format_row(row: list[str]) -> str:
                return "  ".join(
                    x.ljust(widths[i]) if i == 0 else x.rjust(widths[i])
                    for i, x in enumerate(row)
                ).rstrip()
            return "\n".join([format_row(headers), *(format_row(r) for r in rows)])

        def interval(bounds: tuple[float, float] | None, squared: bool = False) -> str:
            if bounds is None:
                return "N/A"
            lo, hi = bounds
            if squared:
                lo, hi = lo * lo, hi * hi
            def value(x: float) -> str:
                return f"{x:.3f}" if isfinite(x) else "N/A"
            if self.alternative == "two-sided":
                return f"({value(lo)}, {value(hi)})"
            return value(lo if self.alternative == "greater" else hi)

        descriptive = table(
            ["Sample", "N", "StDev", "Variance"],
            [[self.name1, str(self.n1), f"{self.std_dev1:.3f}", f"{self.std_dev1**2:.3f}"],
             [self.name2, str(self.n2), f"{self.std_dev2:.3f}", f"{self.std_dev2**2:.3f}"]],
        )
        test = table(
            ["Method", f"{label} for sigma ratio", f"{label} for variance ratio",
             "Test Statistic", "DF1", "DF2", "P-Value"],
            [[_display_variance_method(m.name), interval(m.confidence_interval),
              interval(m.confidence_interval, True),
              "N/A" if m.statistic is None else f"{m.statistic:.2f}",
              "N/A" if m.df1 is None else str(m.df1),
              "N/A" if m.df2 is None else str(m.df2),
              "N/A" if m.p_value is None else f"{m.p_value:.3f}"]
             for m in self.methods],
        )
        descriptions = {
            "F": "Assumes normal data; sensitive to departures from normality.",
            "Bonett": "For continuous data; generally more powerful than Levene.",
            "Levene": "Uses deviations from the sample medians; suitable for continuous data.",
        }
        description = "\n".join(
            f"{_display_variance_method(m.name)}: {descriptions[m.name]}" for m in self.methods
        )
        ratio_hypothesis = f"Variance({self.name1}) / Variance({self.name2})"
        null_ratio = self.hypothesized_ratio * self.hypothesized_ratio
        relation = {"two-sided": "different from", "less": "less than", "greater": "greater than"}[
            self.alternative
        ]
        alpha = 1 - self.confidence_level
        claim = f"{ratio_hypothesis} is {relation} {null_ratio:g}"
        return "\n".join((
            f"Test and CI for Two Variances: {self.name1}, {self.name2}", "",
            "Method", description, "",
            f"Null hypothesis         {ratio_hypothesis} = {null_ratio:g}",
            f"Alternative hypothesis  {ratio_hypothesis} {op} {null_ratio:g}",
            f"Significance level      Alpha = {1 - self.confidence_level:g}", "",
            "Statistics", descriptive, "",
            f"Ratio of standard deviations = {self.ratio:.3f}",
            f"Ratio of variances = {self.ratio**2:.3f}", "", "Tests", test,
            *(f"{m.name} unavailable: {m.unavailable_reason}" for m in self.methods
              if m.unavailable_reason is not None),
            "", conclusion_heading(self.confidence_level, plural=True),
            *(f"{_display_variance_method(m.name)}: {conclusion(m.p_value, alpha, claim)}"
              for m in self.methods),
        ))


def calculate_two_variance(
    data1: np.ndarray,
    data2: np.ndarray,
    *,
    name1: str,
    name2: str,
    hypothesized_ratio: float,
    alternative: Alternative,
    confidence_level: float,
    normal: bool | None,
) -> TwoVarianceResult:
    n1, n2 = len(data1), len(data2)
    with np.errstate(over="ignore", invalid="ignore"):
        s1, s2 = float(np.std(data1, ddof=1)), float(np.std(data2, ddof=1))
        v1, v2 = s1 * s1, s2 * s2
    if not all(isfinite(x) and x > 0 for x in (s1, s2, v1, v2)):
        raise ValueError("both sample variances must be finite and positive")
    ratio = s1 / s2
    if not isfinite(ratio) or ratio <= 0 or not isfinite(ratio * ratio) or ratio * ratio == 0:
        raise ValueError("sample standard deviation and variance ratios must be finite and positive")
    null_variance_ratio = hypothesized_ratio * hypothesized_ratio
    if not isfinite(null_variance_ratio) or null_variance_ratio <= 0:
        raise ValueError("squared hypothesized ratio must be finite and positive")
    log_ratio = log(s1) - log(s2)
    log_null = log(hypothesized_ratio)
    alpha = 1 - confidence_level
    tail = alpha / 2 if alternative == "two-sided" else alpha

    methods: tuple[VarianceRatioMethod, ...] = ()
    if normal is not False:
        df1, df2 = n1 - 1, n2 - 1
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            f_stat = float(np.square(np.float64(ratio) / hypothesized_ratio))
        if not isfinite(f_stat) or f_stat <= 0:
            raise ValueError("F statistic must be finite and positive")
        low_tail = float(stats.f.cdf(f_stat, df1, df2))
        high_tail = float(stats.f.sf(f_stat, df1, df2))
        p = (min(1.0, 2 * min(low_tail, high_tail)) if alternative == "two-sided"
             else high_tail if alternative == "greater" else low_tail)
        lower_quantile = float(stats.f.isf(tail, df1, df2))
        upper_quantile = float(stats.f.ppf(tail, df1, df2))
        if (alternative != "less" and (not isfinite(lower_quantile) or lower_quantile <= 0)
                or alternative != "greater" and (not isfinite(upper_quantile) or upper_quantile <= 0)):
            raise ValueError("F confidence quantile is outside the numerical range")
        lower = ratio / sqrt(lower_quantile) if alternative != "less" else 0.0
        upper = ratio / sqrt(upper_quantile) if alternative != "greater" else float("inf")
        if (alternative != "less" and (not isfinite(lower) or lower <= 0)
                or alternative != "greater" and (not isfinite(upper) or upper <= 0)):
            raise ValueError("F confidence bound is outside the numerical range")
        methods = (VarianceRatioMethod("F", (lower, upper), f_stat, df1, df2, p),)
    z = float(stats.norm.isf(tail))
    bonett_unavailable = None
    if min(n1, n2) < 6:
        bonett_unavailable = "Bonett's method requires at least 6 observations in each sample"
    elif z < 0 or z >= min(n1, n2):
        bonett_unavailable = "confidence level is not supported by Bonett's method for these sample sizes"

    if normal is None and bonett_unavailable is not None:
        methods += (VarianceRatioMethod("Bonett", None, None, None, None, None, bonett_unavailable),)
    elif normal is not True:
        if bonett_unavailable is not None:
            raise ValueError(bonett_unavailable)
        kurtoses = []
        for data, n, s in ((data1, n1, s1), (data2, n2, s2)):
            trim = 1 / (2 * sqrt(n - 4))
            count = n * trim
            whole = int(count)
            fraction = count - whole
            ordered = np.sort(data)
            retained = ordered[whole:n - whole]
            # Minitab also removes fractional weight from the two boundary values.
            center = float((np.sum(retained) - fraction * (retained[0] + retained[-1]))
                           / (n - 2 * count))
            with np.errstate(over="ignore", invalid="ignore"):
                kurtoses.append(float(n * np.sum(((data - center) / s) ** 4) / (n - 1) ** 2))
        if not all(isfinite(k) for k in kurtoses):
            raise ValueError("Bonett kurtosis estimates must be finite")

        def se(log_rho: float) -> float:
            weight = float(expit(log(n1 - 1) + 2 * log(s1) - log(n2 - 1) - 2 * log(s2) - 2 * log_rho))
            pooled = (n1 + n2) * (
                kurtoses[0] * weight**2 / n1 + kurtoses[1] * (1 - weight)**2 / n2
            )
            se2 = (pooled - (n1 - 3) / n1) / (n1 - 1) + (
                pooled - (n2 - 3) / n2
            ) / (n2 - 1)
            if not isfinite(se2) or se2 <= 0:
                raise ValueError("Bonett standard error is not positive and finite")
            return sqrt(se2)

        se_null = se(log_null)
        z_stat = 2 * (log_ratio - log_null) / se_null
        if n1 == n2:
            p_bonett = (float(2 * stats.norm.sf(abs(z_stat))) if alternative == "two-sided"
                        else float(stats.norm.sf(z_stat)) if alternative == "greater"
                        else float(stats.norm.cdf(z_stat)))
            bonett_stat, bonett_df = z_stat**2, 1
        else:
            def tail_probability(a: int, b: int, log_difference: float) -> float:
                def f(z: float) -> float:
                    return log(a / b) + log(b - z) - log(a - z) - z * se_null + 2 * log_difference
                if a < b:
                    turn = (a + b - sqrt((a - b) * (a - b - 4 / se_null))) / 2
                    if f(turn) > 0:
                        return 0.0
                    right = turn
                else:
                    right = float(np.nextafter(float(b), float("-inf"))) if f(0) >= 0 else 0.0
                left = min(-1.0, right - 1.0)
                while f(left) < 0:
                    left *= 2
                root = brentq(f, left, right)
                return float(stats.norm.sf(root))

            p_lower = tail_probability(n1, n2, log_ratio - log_null)
            p_upper = tail_probability(n2, n1, log_null - log_ratio)
            p_bonett = (min(1.0, 2 * min(p_lower, p_upper)) if alternative == "two-sided"
                        else p_lower if alternative == "greater" else p_upper)
            bonett_stat, bonett_df = None, None

        center = log_ratio + (log(n1 / n2) + log(n2 - z) - log(n1 - z)) / 2
        def bound(sign: int) -> float:
            def f(x: float) -> float:
                return 2 * (center - x) + sign * z * se(x)
            left, right = center - 1, center + 1
            while left > -700 and f(left) < 0:
                left -= 1
            while right < 700 and f(right) > 0:
                right += 1
            if f(left) < 0 or f(right) > 0:
                raise ValueError("Bonett confidence bound is outside the numerical range")
            return exp(brentq(f, left, right))
        bonett_lower = bound(-1) if alternative != "less" else 0.0
        bonett_upper = bound(1) if alternative != "greater" else float("inf")

        methods += (VarianceRatioMethod("Bonett", (bonett_lower, bonett_upper),
                                        bonett_stat, bonett_df, None, p_bonett),)

    if normal is not True:
        if alternative != "two-sided" and confidence_level < 0.5:
            raise ValueError("one-sided Levene confidence level must be at least 0.5")
        dev1, dev2 = np.abs(data1 - np.median(data1)), np.abs(data2 - np.median(data2))
        m1, m2 = float(np.mean(dev1)), float(np.mean(dev2))
        df = n1 + n2 - 2
        d1 = float(np.var(dev1, ddof=1))
        d2 = float(np.var(dev2, ddof=1))
        denom = ((n1 - 1) * d1 + (n2 - 1) * null_variance_ratio * d2) / df
        if not isfinite(denom) or denom <= 0:
            raise ValueError("Levene test requires positive finite within-group deviation variance")
        t = (m1 - hypothesized_ratio * m2) / sqrt(denom * (1 / n1 + 1 / n2))
        if not isfinite(t):
            raise ValueError("Levene test statistic must be finite")
        p_levene = (float(2 * stats.t.sf(abs(t), df)) if alternative == "two-sided"
                    else float(stats.t.sf(t, df)) if alternative == "greater"
                    else float(stats.t.cdf(t, df)))
        a = (n1 - 1) * (1 / n1 + 1 / n2) * d1 / df
        b = (n2 - 1) * (1 / n1 + 1 / n2) * d2 / df
        tcrit = float(stats.t.isf(tail, df))
        disc = b * m1**2 + a * m2**2 - tcrit**2 * a * b
        lower = 0.0 if alternative == "less" else float("nan")
        upper = float("inf")
        if disc >= 0:
            root = tcrit * sqrt(disc)
            divisor = m2**2 - tcrit**2 * b
            if alternative != "less" and m1**2 > tcrit**2 * a:
                lower = (m1**2 - tcrit**2 * a) / (m1 * m2 + root)
            if alternative != "greater" and divisor > 0:
                upper = (m1 * m2 + root) / divisor
        methods += (VarianceRatioMethod("Levene", (lower, upper), t**2, 1, df, p_levene),)
    return TwoVarianceResult(
        name1, name2, n1, n2, s1, s2, hypothesized_ratio, alternative,
        confidence_level, methods,
    )
