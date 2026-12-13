"""Confidence interval plots for one or more sample means."""

from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy import stats

from ._chart_common import _validate_name
from ._grouping import _group_indices


def interval_plot(
    data: Iterable[float] | Mapping[str | Real, Iterable[float]], *,
    groups: Iterable[str | Real] | None = None,
    confidence_level: float = 0.95,
    pooled: bool = False,
    bonferroni: bool = False,
    name: str = "Data",
    group_name: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot two-sided t confidence intervals for one or more sample means."""
    _validate_name(name)
    if group_name is not None:
        _validate_name(group_name)
    if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
            or not isfinite(confidence_level) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
    if not isinstance(pooled, bool) or not isinstance(bonferroni, bool):
        raise ValueError("pooled and bonferroni must be booleans")

    def sample_array(sample: Iterable[float]) -> np.ndarray:
        values = np.asarray(list(sample), dtype=float)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("each sample must be a non-empty one-dimensional sequence of finite numbers")
        return values

    if isinstance(data, Mapping):
        if groups is not None:
            raise ValueError("groups cannot be supplied when data is a mapping")
        if not data:
            raise ValueError("data must contain at least one sample")
        _group_indices(data.keys(), len(data))
        labels = [str(label) for label in data]
        samples = [sample_array(sample) for sample in data.values()]
    else:
        values = sample_array(data)
        if groups is None:
            labels, samples = [name], [values]
        else:
            indices = _group_indices(groups, values.size)
            labels = [str(label) for label in indices]
            samples = [values[index] for index in indices.values()]

    if len(set(labels)) != len(labels):
        raise ValueError("group labels must be distinct when displayed as text")
    counts = np.asarray([sample.size for sample in samples])
    if not pooled and np.any(counts < 2):
        raise ValueError("individual intervals require at least two observations per sample")
    degrees = int(np.sum(counts - 1))
    if pooled and degrees < 1:
        raise ValueError("pooled intervals require at least one within-group degree of freedom")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        means = []
        deviations = []
        for sample in samples:
            offsets = sample - sample[0]
            mean_offset = np.mean(offsets)
            means.append(sample[0] + mean_offset)
            centered = offsets - mean_offset
            scale = np.max(np.abs(centered))
            deviations.append(
                scale * np.sqrt(np.sum((centered / scale)**2) / (sample.size - 1))
                if sample.size > 1 and scale > 0 else 0.0
            )
        means = np.asarray(means)
        deviations = np.asarray(deviations)
        if pooled:
            scale = float(np.max(deviations))
            pooled_deviation = (
                scale * np.sqrt(np.sum((counts - 1) * (deviations / scale)**2) / degrees)
                if scale > 0 else 0.0
            )
            standard_errors = pooled_deviation / np.sqrt(counts)
            dfs = np.full(len(samples), degrees)
        else:
            standard_errors = deviations / np.sqrt(counts)
            dfs = counts - 1
        tail_probability = (1 - float(confidence_level)) / (2 * (len(samples) if bonferroni else 1))
        margins = stats.t.isf(tail_probability, dfs) * standard_errors
        lower = means - margins
        upper = means + margins
    if not all(np.isfinite(array).all() for array in (means, deviations, standard_errors, margins, lower, upper)):
        raise ValueError("confidence intervals cannot be represented accurately for these data")
    if any(sample.size > 1 and np.any(sample != sample[0]) and deviation == 0
           for sample, deviation in zip(samples, deviations)):
        raise ValueError("sample variation cannot be represented accurately for these data")
    if np.any(standard_errors == 0) and (np.any(deviations > 0) if pooled else
                                         np.any((deviations > 0) & (standard_errors == 0))):
        raise ValueError("standard errors cannot be represented accurately for these data")
    if np.any((standard_errors > 0) & ((margins == 0) | (lower == means) | (upper == means))):
        raise ValueError("confidence interval bounds cannot be represented accurately for these data")
    if np.any(standard_errors == 0):
        warnings.warn("Estimated standard error is zero; at least one interval collapses to a point.", RuntimeWarning)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    positions = np.arange(1, len(samples) + 1)
    ax.errorbar(positions, means, yerr=margins, fmt="o", color="#345b9a", capsize=4)
    for position, mean in zip(positions, means):
        on_last = len(positions) > 1 and position == positions[-1]
        ax.annotate(
            f"{mean:.6g}", (position, mean), xytext=(-6 if on_last else 6, 0),
            textcoords="offset points", ha="right" if on_last else "left",
            va="center", fontsize="small", color="#345b9a",
        )
    ax.set_xticks(positions, labels)
    interval_kind = "Bonferroni simultaneous" if bonferroni else "Individual"
    variance_kind = "pooled" if pooled else "separate"
    ax.set_title(
        f"Interval Plot of {name}\n"
        f"{interval_kind} {100 * confidence_level:g}% CIs for the mean ({variance_kind} StDev)"
    )
    ax.set_xlabel(group_name or "")
    ax.set_ylabel(name)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    return ax
