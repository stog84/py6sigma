"""One-way analysis of means for independent normal observations."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from numbers import Real

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy import optimize, special, stats
from scipy.stats import qmc

from ._chart_common import _validate_name
from ._grouping import _group_indices


@lru_cache(maxsize=32)
def _balanced_critical_value(groups: int, df: int, alpha: float) -> tuple[float, float]:
    """Integrate the balanced maximum-deviation distribution using scrambled Sobol points."""
    for power in (15, 17, 19):
        maxima = []
        for seed in range(8):
            points = qmc.Sobol(d=groups, scramble=True, seed=seed).random_base2(power)
            normal = special.ndtri(points)
            normal -= normal.mean(axis=1, keepdims=True)
            maxima.append(np.max(np.abs(normal), axis=1) * np.sqrt(groups / (groups - 1)))
        maxima = np.asarray(maxima)

        def probabilities(h: float) -> np.ndarray:
            # Condition on the centered normal means and integrate out pooled variance.
            return np.mean(special.gammainc(df / 2, (df / 2) * (maxima / h) ** 2), axis=1)

        tail = -np.expm1(np.log1p(-alpha) / groups) / 2
        upper = float(stats.t.isf(tail, df)) * 1.01
        root = float(optimize.brentq(lambda h: float(np.mean(probabilities(h))) - alpha,
                                     0.01, upper, xtol=1e-6))
        delta = root * 1e-4
        slope = (float(np.mean(probabilities(root - delta)))
                 - float(np.mean(probabilities(root + delta)))) / (2 * delta)
        if not isfinite(slope) or slope <= 0:
            raise RuntimeError("balanced ANOM critical value could not be resolved")
        error = float(stats.t.isf(0.005, 7) * np.std(probabilities(root), ddof=1)
                      / np.sqrt(8) / slope)
        if error <= 0.001:
            return root, max(error, 1e-6)
    raise RuntimeError("balanced ANOM critical value did not converge to the required numerical precision")


@dataclass(frozen=True)
class AnomGroupResult:
    group: str | Real
    n: int
    mean: float
    lower_decision_limit: float
    upper_decision_limit: float
    signal: bool


@dataclass(frozen=True)
class OneWayAnomResult:
    response_name: str
    group_name: str
    groups: tuple[AnomGroupResult, ...]
    grand_mean: float
    pooled_std_dev: float
    df_error: int
    significance_level: float
    critical_value: float
    critical_value_method: str
    critical_value_uncertainty: float

    def __str__(self) -> str:
        signals = [str(group.group) for group in self.groups if group.signal]
        decision = (f"Groups outside their decision limits: {', '.join(signals)}."
                    if signals else "No group lies outside its decision limits.")
        lines = [
            f"One-way analysis of means: {self.response_name} by {self.group_name}",
            "",
            "H0: Each population group mean equals the weighted grand mean.",
            "Ha: At least one population group mean differs from the weighted grand mean.",
            f"Significance level: alpha = {self.significance_level:g}",
            f"Grand mean = {self.grand_mean:.6g}  Pooled StDev = {self.pooled_std_dev:.6g}  "
            f"Error DF = {self.df_error}",
            f"Critical value = {self.critical_value:.6g} ({self.critical_value_method})",
        ]
        if self.critical_value_uncertainty:
            lines.append(f"Estimated numerical uncertainty in critical value (approximate 99%): "
                         f"+/- {self.critical_value_uncertainty:.3g}")
        lines.extend(["", "Group  N  Mean  LDL  UDL  Signal"])
        lines.extend(
            f"{group.group}  {group.n}  {group.mean:.6g}  "
            f"{group.lower_decision_limit:.6g}  {group.upper_decision_limit:.6g}  "
            f"{'Yes' if group.signal else 'No'}"
            for group in self.groups
        )
        lines.extend([
            "", f"Conclusion at alpha = {self.significance_level:g}: {decision}",
            "No signal does not establish equality. Assumes independent observations, "
            "approximately normal distributions within groups, and a common variance.",
            "Decision limits compare means to the weighted grand mean; they are not control limits.",
        ])
        return "\n".join(lines)

    def plot(self, ax: Axes | None = None) -> Axes:
        """Plot group means and their analysis-of-means decision limits."""
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        positions = np.arange(1, len(self.groups) + 1)
        means = [group.mean for group in self.groups]
        lower = [group.lower_decision_limit for group in self.groups]
        upper = [group.upper_decision_limit for group in self.groups]
        ax.plot(positions, means, color="#345b9a", linewidth=1, marker="o", label="Group mean")
        signals = [group for group in self.groups if group.signal]
        if signals:
            ax.scatter([positions[i] for i, group in enumerate(self.groups) if group.signal],
                       [group.mean for group in signals], color="#bd3d37", zorder=3, label="Signal")
        ax.plot(positions, upper, color="#bd3d37", linestyle="--", label="Decision limits")
        ax.plot(positions, lower, color="#bd3d37", linestyle="--")
        ax.axhline(self.grand_mean, color="#555555", linestyle=":", label="Grand mean")
        for position, group in zip(positions, self.groups):
            ax.annotate(f"{group.mean:.6g}", (position, group.mean), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize="small")
        for value, color in ((upper[-1], "#bd3d37"), (lower[-1], "#bd3d37"),
                             (self.grand_mean, "#555555")):
            ax.annotate(
                f"{value:.6g}", (1, value), xycoords=("axes fraction", "data"),
                xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                fontsize="small", color=color, annotation_clip=False,
            )
        ax.set_xticks(positions, [str(group.group) for group in self.groups])
        ax.set(xlabel=self.group_name, ylabel=self.response_name,
               title=f"Analysis of Means for {self.response_name}\n"
                     f"Significance level = {self.significance_level:g}")
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend()
        return ax


def one_way_anom(
    data: Iterable[float], groups: Iterable[str | Real], *,
    name: str = "Data", group_name: str = "Group", significance_level: float = 0.05,
) -> OneWayAnomResult:
    """Compare group means to the sample-size-weighted grand mean."""
    _validate_name(name)
    _validate_name(group_name)
    if (isinstance(significance_level, (bool, np.bool_)) or not isinstance(significance_level, Real)
            or not isfinite(significance_level) or not 0 < significance_level < 1):
        raise ValueError("significance_level must be a finite number between 0 and 1, exclusive")
    values = np.asarray(list(data), dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("data must be a non-empty one-dimensional sequence of finite numbers")
    grouped = _group_indices(groups, values.size)
    count = len(grouped)
    if count < 2:
        raise ValueError("one-way ANOM requires at least two groups")
    if len({str(label) for label in grouped}) != count:
        raise ValueError("group labels must be distinct when displayed as text")
    df = int(values.size - count)
    if df <= 0:
        raise ValueError("one-way ANOM requires at least one residual degree of freedom")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        offsets = values - values[0]
        grand_offset = float(np.mean(offsets))
        grand_mean = float(values[0] + grand_offset)
        means, deviations, counts = [], [], []
        for indices in grouped.values():
            sample = offsets[indices]
            mean = float(np.mean(sample))
            centered = sample - mean
            scale = float(np.max(np.abs(centered)))
            if scale == 0 and np.any(values[indices] != values[indices[0]]):
                raise ValueError("within-group variation cannot be represented accurately for these data")
            deviation = (scale * np.sqrt(np.sum((centered / scale) ** 2) / (len(sample) - 1))
                         if len(sample) > 1 and scale > 0 else 0.0)
            means.append(mean)
            deviations.append(deviation)
            counts.append(len(sample))
        scale = max(deviations)
        pooled = (scale * np.sqrt(np.sum((np.asarray(counts) - 1)
                                        * (np.asarray(deviations) / scale) ** 2) / df)
                  if scale > 0 else 0.0)
    if not isfinite(grand_mean) or not np.isfinite(means).all() or not isfinite(pooled):
        raise ValueError("ANOM statistics cannot be represented accurately for these data")
    if pooled <= 0:
        raise ValueError("within-group variation must be positive")

    alpha = float(significance_level)
    uncertainty = 0.0
    if count == 2 and counts[0] == counts[1]:
        critical = float(stats.t.isf(alpha / 2, df))
        method = "two-sided t"
    elif len(set(counts)) == 1 and 0.001 <= alpha <= 0.1:
        if count > 30:
            raise ValueError("balanced ANOM numerical integration supports at most 30 groups")
        critical, uncertainty = _balanced_critical_value(count, df, alpha)
        method = "balanced ANOM, numerical integration"
    else:
        tail = -np.expm1(np.log1p(-alpha) / count) / 2
        critical = float(stats.t.isf(tail, df))
        method = "Sidak-type t approximation"
    if not isfinite(critical):
        raise ValueError("ANOM critical value cannot be represented for this significance level")

    summaries = []
    for label, n, mean in zip(grouped, counts, means):
        se = pooled * np.sqrt((values.size - n) / (values.size * n))
        margin = critical * se
        actual_mean = float(values[0] + mean)
        lower = float(grand_mean - margin)
        upper = float(grand_mean + margin)
        if not all(isfinite(x) for x in (se, margin, actual_mean, lower, upper)) or (
            se <= 0 or margin <= 0 or lower == grand_mean or upper == grand_mean
        ):
            raise ValueError("ANOM decision limits cannot be represented accurately for these data")
        if uncertainty and abs(abs(mean - grand_offset) - margin) <= uncertainty * se:
            raise RuntimeError("group decision is too close to the estimated numerical decision limit")
        summaries.append(AnomGroupResult(
            label, n, actual_mean, lower, upper, abs(mean - grand_offset) > margin
        ))
    return OneWayAnomResult(
        name, group_name, tuple(summaries), grand_mean, float(pooled), df, alpha,
        critical, method, uncertainty,
    )
