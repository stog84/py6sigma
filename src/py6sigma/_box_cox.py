"""Box-Cox transformation using within-process variation."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Iterable

import numpy as np
from scipy.optimize import minimize_scalar
from statsmodels.stats.diagnostic import normal_ad

from ._control_charts import _D2_TWO, _c4, _subgroups


@dataclass(frozen=True)
class BoxCoxResult:
    """Transformed observations and the lambda used to transform them."""

    transformed: tuple[float, ...]
    lambda_value: float
    estimated: bool
    subgroup_size: int
    standardized_stdev: float | None

    def __str__(self) -> str:
        method = "estimated from within-process variation" if self.estimated else "specified"
        return (
            f"Box-Cox Transformation\n\nLambda = {self.lambda_value:.6g} ({method})\n"
            f"Observations = {len(self.transformed)}; subgroup size = {self.subgroup_size}\n"
            "The transformation does not establish process stability or normality."
        )


@dataclass(frozen=True)
class BoxCoxCandidate:
    transformation: BoxCoxResult
    statistic: float
    p_value: float


@dataclass(frozen=True)
class BoxCoxExplorationResult:
    """Exploratory normality diagnostics for several fixed transformations."""

    original_statistic: float
    original_p_value: float
    significance_level: float
    candidates: tuple[BoxCoxCandidate, ...]
    proposed: BoxCoxCandidate | None

    def __str__(self) -> str:
        original = ("reject H0; evidence of non-normality"
                    if self.original_p_value <= self.significance_level
                    else "do not reject H0; normality is not established")
        lines = [
            "Exploratory Box-Cox Normality Comparison", "",
            "H0: the population distribution is normal",
            "Ha: the population distribution is not normal",
            f"Significance level = {self.significance_level:g}",
            f"Original: AD = {self.original_statistic:.4f}, p = {self.original_p_value:.4g}; {original}.",
            "", "Candidates (applied to the original data)",
            "Lambda          AD    Nominal p  Nominal decision",
        ]
        lines.extend(
            f"{candidate.transformation.lambda_value:>6g}  {candidate.statistic:>10.4f}  "
            f"{candidate.p_value:>11.4g}  "
            f"{'reject H0' if candidate.p_value <= self.significance_level else 'do not reject H0'}"
            for candidate in self.candidates
        )
        if self.original_p_value > self.significance_level:
            lines.append("\nThe original normality test did not reject H0; a transformation may not be needed.")
        if self.proposed is None:
            lines.append("\nNo candidate has a nominal p-value above the significance level.")
        else:
            lines.append(
                "\nProposed: first candidate with nominal p > significance level; "
                f"lambda = {self.proposed.transformation.lambda_value:g}."
            )
        lines.extend((
            "Candidate p-values are exploratory and not calibrated for selection on the same data.",
            "Failure to reject normality does not prove normality.",
            "The tests assume independent observations from one distribution.",
            "Assess process stability, outliers, and probability plots.",
        ))
        return "\n".join(lines)


def box_cox_explore(
    data: Iterable[float], *, significance_level: float = 0.05,
) -> BoxCoxExplorationResult:
    """Try common powers in order and propose the first nominal non-rejection."""
    if (isinstance(significance_level, (bool, np.bool_))
            or not isinstance(significance_level, Real) or not isfinite(significance_level)
            or not 0 < significance_level < 1):
        raise ValueError("significance_level must be a finite number between 0 and 1, exclusive")
    values = _positive_data(data)
    if values.size < 5:
        raise ValueError("normality tests require at least five observations")
    if np.ptp(values) == 0:
        raise ValueError("normality tests require nonconstant data")

    def normality(sample: np.ndarray) -> tuple[float, float]:
        if np.ptp(sample) == 0:
            raise ValueError("normality tests require nonconstant transformed data")
        statistic, p_value = normal_ad(sample)
        if not isfinite(statistic) or not isfinite(p_value):
            raise ValueError("Anderson-Darling normality statistics could not be computed")
        return float(statistic), float(p_value)

    original_statistic, original_p_value = normality(values)
    candidates = []
    for power in (0.5, 0.0, -0.5, -1.0, 2.0):
        transformation = box_cox(values, lambda_value=power)
        statistic, p_value = normality(np.asarray(transformation.transformed))
        candidates.append(BoxCoxCandidate(transformation, statistic, p_value))
    proposed = next((candidate for candidate in candidates
                     if candidate.p_value > significance_level), None)
    return BoxCoxExplorationResult(
        original_statistic, original_p_value, float(significance_level), tuple(candidates), proposed
    )


def _positive_data(data: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(data), dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("data must contain at least two finite, strictly positive observations")
    return values


def box_cox(
    data: Iterable[float], *, subgroup_size: int = 1, lambda_value: float | None = None
) -> BoxCoxResult:
    """Transform positive time-ordered observations; estimate lambda when omitted.

    For individuals, estimation minimizes standardized average moving range;
    for equal-sized subgroups, it minimizes standardized pooled within variation.
    """
    if (isinstance(subgroup_size, (bool, np.bool_))
            or not isinstance(subgroup_size, Integral) or subgroup_size < 1):
        raise ValueError("subgroup_size must be a positive integer")
    if lambda_value is not None and (
        isinstance(lambda_value, (bool, np.bool_)) or not isinstance(lambda_value, Real)
        or not isfinite(lambda_value) or not -5 <= lambda_value <= 5
    ):
        raise ValueError("lambda_value must be a finite number between -5 and 5")

    values = _positive_data(data)
    n = int(subgroup_size)
    groups = _subgroups(values, n) if n > 1 else None
    logs = np.log(values)
    centered = logs - np.mean(logs)

    if lambda_value is None:
        if np.max(np.abs(centered)) * 5 > 300:
            raise ValueError("data range is too large to estimate lambda accurately")

        def within_variation(power: float) -> float:
            scaled = centered if power == 0 else np.expm1(power * centered) / power
            if groups is None:
                return float(np.mean(np.abs(np.diff(scaled))) / _D2_TWO)
            rows = scaled.reshape(groups.shape)
            pooled = np.sqrt(np.mean(np.var(rows, axis=1, ddof=1)))
            return float(pooled / _c4(rows.shape[0] * (n - 1) + 1))

        baseline = within_variation(0.0)
        if not isfinite(baseline) or baseline <= 0:
            raise ValueError("within-process variation must be finite and positive to estimate lambda")
        fit = minimize_scalar(
            within_variation, bounds=(-5.0, 5.0), method="bounded",
            options={"xatol": 1e-10},
        )
        if not fit.success or not isfinite(fit.fun):
            raise ValueError("lambda estimation did not converge")
        candidates = [(-5.0, within_variation(-5.0)), (float(fit.x), float(fit.fun)),
                      (5.0, within_variation(5.0))]
        power, variation = min(candidates, key=lambda item: item[1])
        # Bounded optimization resolves a zero minimum only to about sqrt(eps).
        if abs(power) < 4 * np.sqrt(np.finfo(float).eps):
            power, variation = 0.0, baseline
        with np.errstate(over="ignore", invalid="ignore"):
            stdev = float(np.exp(np.mean(logs)) * variation)
        if not isfinite(stdev) or stdev <= 0:
            raise ValueError("standardized within-process variation cannot be represented")
    else:
        power = float(lambda_value)
        stdev = None

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        transformed = logs if power == 0 else np.exp(power * logs)
    if not np.isfinite(transformed).all() or (power != 0 and np.any(transformed == 0)):
        raise ValueError("transformed values cannot be represented accurately")
    return BoxCoxResult(tuple(float(value) for value in transformed), power,
                        lambda_value is None, n, stdev)
