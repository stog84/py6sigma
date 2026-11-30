"""Linear and polynomial regression with residual diagnostics."""

from dataclasses import dataclass, field
from math import comb, isfinite, sqrt
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats
from statsmodels.regression.linear_model import OLS

from ._hypothesis import conclusion_heading


@dataclass(frozen=True)
class RegressionCoefficient:
    term: str
    estimate: float
    standard_error: float
    t_value: float | None
    p_value: float | None
    confidence_interval: tuple[float, float] | None


@dataclass(frozen=True)
class LackOfFitResult:
    df: int
    ss: float
    pure_error_df: int
    pure_error_ss: float
    f_value: float | None
    p_value: float | None


@dataclass(frozen=True)
class LinearRegressionResult:
    response_name: str
    predictor_name: str
    confidence_level: float
    n: int
    coefficients: tuple[RegressionCoefficient, ...]
    fitted_values: tuple[float, ...]
    residuals: tuple[float, ...]
    residual_std_dev: float
    r_squared: float
    adjusted_r_squared: float
    predicted_r_squared: float | None
    regression_ss: float
    error_ss: float
    total_ss: float
    f_value: float | None
    p_value: float | None
    lack_of_fit: LackOfFitResult | None
    predictor_values: tuple[float, ...] = ()
    response_values: tuple[float, ...] = ()
    degree: int = 1
    _normalized_coefficients: tuple[float, ...] = field(default=(), repr=False)
    _normalization: tuple[float, float, float, float, float] | None = field(default=None, repr=False)

    def _equation(self, precision: str) -> str:
        terms = [f"{self.response_name} = {format(self.coefficients[0].estimate, precision)}"]
        for power, coefficient in enumerate(self.coefficients[1:], 1):
            term = self.predictor_name if power == 1 else f"{self.predictor_name}^{power}"
            sign = "+" if coefficient.estimate >= 0 else "-"
            terms.append(f"{sign} {format(abs(coefficient.estimate), precision)} {term}")
        return " ".join(terms)

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        def number(value: float | None, decimals: int = 4) -> str:
            return "N/A" if value is None else f"{value:.{decimals}f}"

        def p_text(value: float | None) -> str:
            return "N/A" if value is None else "<0.001" if value < 0.0005 else f"{value:.3f}"

        coefficient_format = ".4f" if self.degree == 1 else ".6g"
        rows = [
            [c.term, format(c.estimate, coefficient_format), format(c.standard_error, coefficient_format),
             number(c.t_value, 2), p_text(c.p_value),
             "N/A" if c.confidence_interval is None else
             f"({format(c.confidence_interval[0], coefficient_format)}, "
             f"{format(c.confidence_interval[1], coefficient_format)})"]
            for c in self.coefficients
        ]
        predicted = "N/A" if self.predicted_r_squared is None else f"{max(0, self.predicted_r_squared) * 100:.2f}%"
        error_df = self.n - self.degree - 1
        anova = [
            ["Regression", str(self.degree), number(self.regression_ss), number(self.regression_ss / self.degree),
             number(self.f_value, 2), p_text(self.p_value)],
            ["Error", str(error_df), number(self.error_ss), number(self.error_ss / error_df), "", ""],
        ]
        if self.lack_of_fit is not None:
            lof = self.lack_of_fit
            anova.extend((
                ["  Lack-of-Fit", str(lof.df), number(lof.ss), number(lof.ss / lof.df),
                 number(lof.f_value, 2), p_text(lof.p_value)],
                ["  Pure Error", str(lof.pure_error_df), number(lof.pure_error_ss),
                 number(lof.pure_error_ss / lof.pure_error_df), "", ""],
            ))
        anova.append(["Total", str(self.n - 1), number(self.total_ss), "", "", ""])
        if self.degree == 1:
            null = f"The slope for {self.predictor_name} = 0"
            alternative = f"The slope for {self.predictor_name} != 0"
        else:
            null = "All non-constant polynomial coefficients = 0"
            alternative = "At least one non-constant polynomial coefficient != 0"
        lines = [
            f"Regression Analysis: {self.response_name} versus {self.predictor_name}", "",
            "Method",
            *([f"Model type: {'quadratic' if self.degree == 2 else 'cubic'}"] if self.degree > 1 else []),
            "Ordinary least squares; inference assumes independent, normally distributed errors with constant variance.",
            "Check residual plots for model adequacy. Association does not establish causation.", "",
            "Test",
            f"Null hypothesis         {null}",
            f"Alternative hypothesis  {alternative}",
            f"Significance level      Alpha = {1 - self.confidence_level:g}", "",
            "Coefficients",
            table(["Term", "Coef", "SE Coef", "T-Value", "P-Value",
                   f"{100 * self.confidence_level:g}% CI"], rows), "",
            "Regression Equation",
            self._equation(coefficient_format), "",
            "Model Summary",
            f"S = {self.residual_std_dev:.4f}  R-Sq = {self.r_squared * 100:.2f}%  "
            f"R-Sq(adj) = {self.adjusted_r_squared * 100:.2f}%  R-Sq(pred) = {predicted}",
        ]
        if self.predicted_r_squared is None:
            lines.append("Predicted R-Sq unavailable: a leave-one-out fit has no or numerically insufficient predictor variation.")
        elif self.predicted_r_squared < 0:
            lines.append("Predicted R-Sq is displayed as 0% because the calculated value is negative.")
        lines.extend((
            "", "Analysis of Variance", table(["Source", "DF", "Adj SS", "Adj MS", "F-Value", "P-Value"], anova),
        ))
        if self.lack_of_fit is not None and self.lack_of_fit.p_value is None:
            lines.append("Lack-of-fit test unavailable: pure error variance is zero or residual variation is numerically zero.")
        if self.p_value is None:
            statement = "Conclusion unavailable because residual variation is zero or numerically indistinguishable from zero."
        elif self.p_value <= 1 - self.confidence_level:
            if self.degree == 1:
                statement = f"{self.predictor_name} has a statistically significant linear association with {self.response_name}."
            else:
                statement = (f"The polynomial model indicates a statistically significant association "
                             f"between {self.predictor_name} and {self.response_name}.")
        else:
            relation = "linear" if self.degree == 1 else "polynomial"
            statement = (f"There is insufficient evidence of a {relation} association "
                         f"between {self.predictor_name} and {self.response_name}.")
        lines.extend((
            "", f"{conclusion_heading(self.confidence_level)}: {statement}",
            f"Model fit: The model explains {self.r_squared * 100:.2f}% of the observed variation "
            f"in {self.response_name} (adjusted R-Sq = {self.adjusted_r_squared * 100:.2f}%).",
        ))
        if self.degree > 1:
            lines.append("The overall test does not establish that higher-order terms are needed.")
        lines.extend(("", "Attention: regression alone does not establish causation."))
        return "\n".join(lines)

    def fitted_line_plot(self, ax: Axes | None = None) -> Axes:
        """Plot observed data and the fitted regression line."""
        if len(self.predictor_values) != self.n or len(self.response_values) != self.n:
            raise ValueError("original predictor and response observations are unavailable")
        if ax is None:
            figure, ax = plt.subplots(figsize=(10, 6), layout="constrained")
            figure.set_layout_engine("constrained", w_pad=0.12)
        x = np.asarray(self.predictor_values)
        endpoints = np.array([int(np.argmin(x)), int(np.argmax(x))])
        ax.scatter(x, self.response_values, s=28, color="#cb332d")
        if self.degree == 1:
            line_x = x[endpoints]
            line_y = np.asarray(self.fitted_values)[endpoints]
        else:
            if self._normalization is None or len(self._normalized_coefficients) != self.degree + 1:
                raise ValueError("polynomial fit data are unavailable")
            x_mean, x_scale, x_correction, y_mean, y_correction = self._normalization
            line_x = np.linspace(x[endpoints[0]], x[endpoints[1]], 201)
            normalized = (line_x - x_mean) / x_scale - x_correction
            line_y = y_mean + (y_correction + np.polynomial.polynomial.polyval(
                normalized, self._normalized_coefficients
            ))
        ax.plot(line_x, line_y, color="#345b9a", linewidth=1.5)
        ax.set(title=f"Fitted Line Plot\n{self._equation('.4g')}", xlabel=self.predictor_name, ylabel=self.response_name)
        summary = (
            f"S          {self.residual_std_dev:.4f}\n"
            f"R-Sq       {self.r_squared * 100:.1f}%\n"
            f"R-Sq(adj)  {self.adjusted_r_squared * 100:.1f}%"
        )
        ax.text(
            1.03, 1, summary, transform=ax.transAxes, va="top", fontfamily="monospace",
            bbox={"boxstyle": "square,pad=0.4", "facecolor": "white", "edgecolor": "#999999"},
        )
        return ax

    def residual_plots(self) -> Figure:
        """Return normal probability, versus fits, histogram and versus order plots."""
        residuals = np.asarray(self.residuals)
        fitted = np.asarray(self.fitted_values)
        figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        quantiles, ordered = stats.probplot(residuals, dist="norm", fit=False)
        axes[0, 0].scatter(quantiles, ordered, s=22, color="#345b9a")
        axes[0, 0].set(title="Normal Probability Plot", xlabel="Normal quantile", ylabel="Residual")
        axes[0, 1].scatter(fitted, residuals, s=22, color="#345b9a")
        axes[0, 1].axhline(0, color="#777777", linestyle="--", linewidth=1)
        axes[0, 1].set(title="Versus Fits", xlabel="Fitted value", ylabel="Residual")
        axes[1, 0].hist(residuals, color="#345b9a", edgecolor="white")
        axes[1, 0].set(title="Histogram", xlabel="Residual", ylabel="Frequency")
        axes[1, 1].plot(np.arange(1, self.n + 1), residuals, marker="o", markersize=4, color="#345b9a")
        axes[1, 1].axhline(0, color="#777777", linestyle="--", linewidth=1)
        axes[1, 1].set(title="Versus Order", xlabel="Observation order", ylabel="Residual")
        figure.suptitle(f"Residual Plots for {self.response_name}")
        return figure


def _regression_coefficients(
    terms: Iterable[tuple[str, float, float]],
    df_error: int,
    confidence_level: float,
    inference_available: bool,
) -> tuple[RegressionCoefficient, ...]:
    critical = float(stats.t.isf((1 - confidence_level) / 2, df_error))
    coefficients = []
    for term, estimate, standard_error in terms:
        t_value = estimate / standard_error if inference_available and standard_error > 0 else None
        p_value = float(2 * stats.t.sf(abs(t_value), df_error)) if t_value is not None else None
        margin = critical * standard_error
        bounds = (estimate - margin, estimate + margin) if inference_available and standard_error > 0 else None
        if (bounds is not None and not all(isfinite(value) for value in bounds)) or (
            t_value is not None and not isfinite(t_value)
        ):
            raise ValueError("regression coefficient inference is outside the numerical range")
        coefficients.append(RegressionCoefficient(term, estimate, standard_error, t_value, p_value, bounds))
    return tuple(coefficients)


def _predicted_r_squared(residuals: np.ndarray, leverage: np.ndarray, total_ss: float) -> float | None:
    if np.any(leverage >= 1 - 1e-12):
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = 1 - float(np.sum((residuals / (1 - leverage))**2)) / total_ss
    if not isfinite(result):
        raise ValueError("predicted R-Sq is outside the numerical range")
    return result


def _lack_of_fit(
    predictor: np.ndarray, residuals: np.ndarray, degree: int, inference_available: bool,
) -> LackOfFitResult | None:
    _, inverse, counts = np.unique(predictor, return_inverse=True, return_counts=True)
    distinct, n = len(counts), len(predictor)
    if not degree + 1 < distinct < n:
        return None
    means = np.bincount(inverse, weights=residuals) / counts
    lack_ss = float(np.sum(counts * means**2))
    pure_ss = float(np.sum((residuals - means[inverse])**2))
    lack_df, pure_df = distinct - degree - 1, n - distinct
    lack_f = (lack_ss / lack_df) / (pure_ss / pure_df) if inference_available and pure_ss > 0 else None
    if not all(isfinite(value) for value in (lack_ss, pure_ss)) or (
        lack_f is not None and not isfinite(lack_f)
    ):
        raise ValueError("lack-of-fit results are outside the numerical range")
    lack_p = float(stats.f.sf(lack_f, lack_df, pure_df)) if lack_f is not None else None
    return LackOfFitResult(lack_df, lack_ss, pure_df, pure_ss, lack_f, lack_p)


def calculate_linear_regression(
    response: np.ndarray,
    predictor: np.ndarray,
    response_name: str,
    predictor_name: str,
    confidence_level: float,
) -> LinearRegressionResult:
    n = len(response)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x_mean, y_mean = float(np.mean(predictor)), float(np.mean(response))
        x_centered, y_centered = predictor - x_mean, response - y_mean
        x_scale = float(np.max(np.abs(x_centered)))
        total_ss = float(np.sum(y_centered**2))
    if not all(isfinite(value) for value in (x_mean, y_mean, x_scale, total_ss)) or x_scale <= 0 or total_ss <= 0:
        raise ValueError("predictor and response must have positive finite variation")
    x_normalized = x_centered / x_scale
    x_correction = float(np.mean(x_normalized))
    y_correction = float(np.mean(y_centered))
    x_normalized = x_normalized - x_correction
    y_centered = y_centered - y_correction
    total_ss = float(np.sum(y_centered**2))
    if not isfinite(total_ss) or total_ss <= 0:
        raise ValueError("predictor and response must have positive finite variation")
    fit = OLS(y_centered, np.column_stack((np.ones(n), x_normalized))).fit()
    fitted = y_mean + (y_correction + fit.fittedvalues)
    residuals = fit.resid
    sse = float(np.sum(residuals**2))
    regression_ss = float(np.sum((fit.fittedvalues - np.mean(fit.fittedvalues))**2))
    x_ss = float(np.sum(x_normalized**2))
    slope = float(fit.params[1] / x_scale)
    intercept = float(y_mean + y_correction + fit.params[0] - slope * x_mean - fit.params[1] * x_correction)
    mse = sse / (n - 2)
    s = sqrt(mse)
    inference_available = sqrt(sse) > 32 * np.finfo(float).eps * sqrt(n) * float(np.max(np.abs(y_centered)))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        slope_se = float(s / sqrt(x_ss) / x_scale)
        intercept_se = float(s * np.hypot(1 / sqrt(n), (x_mean / x_scale + x_correction) / sqrt(x_ss)))
    if not all(isfinite(value) for value in (
        sse, regression_ss, slope, intercept, mse, slope_se, intercept_se,
    )) or not np.isfinite(fitted).all() or not np.isfinite(residuals).all():
        raise ValueError("regression results must be finite")
    coefficients = _regression_coefficients(
        (("Constant", intercept, intercept_se), (predictor_name, slope, slope_se)),
        n - 2, confidence_level, inference_available,
    )
    f_value = regression_ss / mse if inference_available and mse > 0 else None
    p_value = float(stats.f.sf(f_value, 1, n - 2)) if f_value is not None else None
    if f_value is not None and not isfinite(f_value):
        raise ValueError("regression F statistic is outside the numerical range")
    leverage = 1 / n + x_normalized**2 / x_ss
    predicted_r_squared = _predicted_r_squared(residuals, leverage, total_ss)
    lack_of_fit = _lack_of_fit(predictor, residuals, 1, inference_available)
    return LinearRegressionResult(
        response_name, predictor_name, confidence_level, n, coefficients,
        tuple(float(v) for v in fitted), tuple(float(v) for v in residuals), s,
        1 - sse / total_ss, 1 - mse / (total_ss / (n - 1)), predicted_r_squared,
        regression_ss, sse, total_ss, f_value, p_value, lack_of_fit,
        predictor_values=tuple(float(v) for v in predictor),
        response_values=tuple(float(v) for v in response),
    )


def calculate_polynomial_regression(
    response: np.ndarray,
    predictor: np.ndarray,
    response_name: str,
    predictor_name: str,
    confidence_level: float,
    *,
    degree: int,
) -> LinearRegressionResult:
    n = len(response)
    df_error = n - degree - 1
    with np.errstate(over="ignore", invalid="ignore"):
        x_mean, y_mean = float(np.mean(predictor)), float(np.mean(response))
        x_centered, y_centered = predictor - x_mean, response - y_mean
        x_scale = float(np.max(np.abs(x_centered)))
        y_correction = float(np.mean(y_centered))
        y_centered = y_centered - y_correction
        total_ss = float(np.sum(y_centered**2))
    if not all(isfinite(v) for v in (x_mean, y_mean, x_scale, y_correction, total_ss)) or x_scale <= 0 or total_ss <= 0:
        raise ValueError("predictor and response must have positive finite variation")
    x_normalized = x_centered / x_scale
    x_correction = float(np.mean(x_normalized))
    x_normalized = x_normalized - x_correction
    design = np.vander(x_normalized, degree + 1, increasing=True)
    if np.linalg.matrix_rank(design) < degree + 1:
        raise ValueError(f"degree {degree} requires at least {degree + 1} distinct, well-conditioned predictor values")
    fit = OLS(y_centered, design).fit()
    fitted = y_mean + (y_correction + fit.fittedvalues)
    residuals = fit.resid
    sse = float(np.sum(residuals**2))
    regression_ss = float(np.sum((fit.fittedvalues - np.mean(fit.fittedvalues))**2))
    mse = sse / df_error
    s = sqrt(mse)
    inference_available = sqrt(sse) > 32 * np.finfo(float).eps * sqrt(n) * float(np.max(np.abs(y_centered)))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        offset = np.float64(-x_mean / x_scale - x_correction)
        scale = np.float64(1 / x_scale)
        transform = np.zeros((degree + 1, degree + 1))
        for power in range(degree + 1):
            for original_power in range(power + 1):
                transform[original_power, power] = (
                    comb(power, original_power) * offset**(power - original_power) * scale**original_power
                )
        estimates = transform @ fit.params
        estimates[0] += y_mean + y_correction
        error_weights = transform @ np.linalg.pinv(design)
        standard_errors = s * np.hypot.reduce(error_weights, axis=1)
    if not all(isfinite(v) for v in (sse, regression_ss, mse)) or not all(
        np.isfinite(values).all() for values in (fitted, residuals, transform, estimates, standard_errors)
    ):
        raise ValueError("polynomial regression results are outside the numerical range")
    terms = []
    for power, (estimate_value, error_value) in enumerate(zip(estimates, standard_errors)):
        term = "Constant" if power == 0 else predictor_name if power == 1 else f"{predictor_name}^{power}"
        terms.append((term, float(estimate_value), float(error_value)))
    coefficients = _regression_coefficients(terms, df_error, confidence_level, inference_available)
    f_value = (regression_ss / degree) / mse if inference_available and mse > 0 else None
    if f_value is not None and not isfinite(f_value):
        raise ValueError("regression F statistic is outside the numerical range")
    p_value = float(stats.f.sf(f_value, degree, df_error)) if f_value is not None else None
    q, _ = np.linalg.qr(design, mode="reduced")
    leverage = np.sum(q**2, axis=1)
    predicted_r_squared = _predicted_r_squared(residuals, leverage, total_ss)
    lack_of_fit = _lack_of_fit(predictor, residuals, degree, inference_available)
    return LinearRegressionResult(
        response_name, predictor_name, confidence_level, n, coefficients,
        tuple(float(v) for v in fitted), tuple(float(v) for v in residuals), s,
        1 - sse / total_ss, 1 - mse / (total_ss / (n - 1)), predicted_r_squared,
        regression_ss, sse, total_ss, f_value, p_value, lack_of_fit,
        predictor_values=tuple(float(v) for v in predictor),
        response_values=tuple(float(v) for v in response),
        degree=degree,
        _normalized_coefficients=tuple(float(v) for v in fit.params),
        _normalization=(x_mean, x_scale, x_correction, y_mean, y_correction),
    )
