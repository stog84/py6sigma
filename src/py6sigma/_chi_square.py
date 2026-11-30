"""Chi-square tests of association for a two-way count table."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Iterable

import numpy as np
from scipy import special, stats

from ._hypothesis import conclusion, conclusion_heading


@dataclass(frozen=True)
class ChiSquareMethod:
    method: str
    statistic: float
    p_value: float | None


@dataclass(frozen=True)
class ChiSquareResult:
    row_name: str
    column_name: str
    row_labels: tuple[str, ...]
    column_labels: tuple[str, ...]
    observed: tuple[tuple[int, ...], ...]
    expected: tuple[tuple[float, ...], ...]
    contributions: tuple[tuple[float, ...], ...]
    row_totals: tuple[int, ...]
    column_totals: tuple[int, ...]
    total: int
    degrees_of_freedom: int
    confidence_level: float
    methods: tuple[ChiSquareMethod, ChiSquareMethod]
    min_expected_count: float
    expected_below_five: int

    def __str__(self) -> str:
        def table(headers: list[str], rows: list[list[str]]) -> str:
            widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
            return "\n".join(
                "  ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                          for i, value in enumerate(row)).rstrip()
                for row in (headers, *rows)
            )

        rows = []
        for label, observed, expected, total in zip(
            self.row_labels, self.observed, self.expected, self.row_totals,
        ):
            rows.append([label, *(str(value) for value in observed), str(total)])
            rows.append(["  Expected", *(f"{value:.2f}" for value in expected), ""])
        rows.append(["Total", *(str(value) for value in self.column_totals), str(self.total)])
        test_rows = [
            [method.method, f"{method.statistic:.3f}", str(self.degrees_of_freedom),
             "N/A" if method.p_value is None else
             "<0.001" if method.p_value < 0.0005 else f"{method.p_value:.3f}"]
            for method in self.methods
        ]
        lines = [
            f"Chi-Square Test for Association: {self.row_name} and {self.column_name}", "",
            "Method",
            "Pearson and likelihood-ratio chi-square tests; no continuity correction.",
            "Assumes independent observations and mutually exclusive categories without structural zeros.", "",
            "Observed and Expected Counts",
            table([self.row_name, *self.column_labels, "Total"], rows), "",
            "Test",
            f"Null hypothesis         {self.row_name} and {self.column_name} are independent",
            f"Alternative hypothesis  {self.row_name} and {self.column_name} are associated",
            f"Significance level      Alpha = {1 - self.confidence_level:g}",
            table(["Method", "Chi-Square", "DF", "P-Value"], test_rows),
        ]
        cell_count = len(self.row_labels) * len(self.column_labels)
        if self.expected_below_five:
            lines.append(
                f"Warning: {self.expected_below_five} of {cell_count} expected counts "
                f"({100 * self.expected_below_five / cell_count:.1f}%) are below 5; "
                f"minimum = {self.min_expected_count:.2f}. The chi-square approximation may be unreliable."
            )
        if self.min_expected_count < 1:
            lines.append("P-values are unavailable because an expected count is below 1.")
        lines.extend(("", f"{conclusion_heading(self.confidence_level, plural=True)}:"))
        for method in self.methods:
            statement = conclusion(
                method.p_value, 1 - self.confidence_level,
                f"{self.row_name} and {self.column_name} are associated",
            )
            lines.append(f"{method.method}: {statement}")
        lines.extend(("", "Attention: association alone does not establish causation."))
        return "\n".join(lines)


def _labels(values: Iterable[str | Real] | None, count: int, prefix: str) -> tuple[str, ...]:
    if values is None:
        return tuple(f"{prefix} {i + 1}" for i in range(count))
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{prefix.lower()} labels must be a sequence of labels")
    labels = []
    for value in values:
        if isinstance(value, str):
            label = value
        elif isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
            label = str(value)
        elif isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value):
            label = str(value)
        else:
            raise ValueError(f"{prefix.lower()} labels must be non-empty strings or finite numbers")
        if not label.strip() or "\n" in label or "\r" in label:
            raise ValueError(f"{prefix.lower()} labels must be non-empty single-line values")
        labels.append(label)
    if len(labels) != count:
        raise ValueError(f"{prefix.lower()} labels must match the table dimensions")
    if len(set(labels)) != count:
        raise ValueError(f"{prefix.lower()} labels must be distinct")
    return tuple(labels)


def chi_square_test(
    observed: Iterable[Iterable[Real]],
    *,
    row_labels: Iterable[str | Real] | None = None,
    column_labels: Iterable[str | Real] | None = None,
    row_name: str = "Rows",
    column_name: str = "Columns",
    confidence_level: float = 0.95,
) -> ChiSquareResult:
    """Test independence for an observed two-way table of nonnegative integer counts."""
    for value, name in ((row_name, "row_name"), (column_name, "column_name")):
        if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"{name} must be a non-empty single-line string")
    if (isinstance(confidence_level, bool) or not isinstance(confidence_level, Real)
            or not isfinite(confidence_level) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be a finite number between 0 and 1, exclusive")
    try:
        raw = np.asarray([list(row) for row in observed], dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("observed must be a rectangular table with at least two rows and two columns") from exc
    if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] < 2:
        raise ValueError("observed must be a rectangular table with at least two rows and two columns")
    counts = []
    for row in raw:
        converted = []
        for value in row:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError("observed counts must be nonnegative finite integers")
            if isinstance(value, Integral):
                count = int(value)
            else:
                if not isfinite(value) or value < 0 or value > 2**53 or int(value) != value:
                    raise ValueError("observed counts must be nonnegative finite integers")
                count = int(value)
            if not 0 <= count <= 2**53:
                raise ValueError("observed counts must be nonnegative integers within the exact numeric range")
            converted.append(count)
        counts.append(tuple(converted))
    total = sum(sum(row) for row in counts)
    if total > 2**53:
        raise ValueError("total count must not exceed the exact numeric range")
    array = np.asarray(counts, dtype=float)
    if np.any(array.sum(axis=0) == 0) or np.any(array.sum(axis=1) == 0):
        raise ValueError("each row and column must have a positive total")
    row_names = _labels(row_labels, array.shape[0], "Row")
    column_names = _labels(column_labels, array.shape[1], "Column")
    pearson = stats.chi2_contingency(array, correction=False)
    expected = pearson.expected_freq
    with np.errstate(over="ignore", invalid="ignore"):
        contributions = (array - expected)**2 / expected
        delta = (array - expected) / expected
        small = np.abs(delta) < 1e-4
        # The series avoids cancellation when observed and expected counts are nearly equal.
        terms = np.empty_like(array)
        d = delta[small]
        terms[small] = expected[small] * d**2 * (0.5 - d / 6 + d**2 / 12 - d**3 / 20)
        terms[~small] = (
            special.xlogy(array[~small], array[~small] / expected[~small])
            - array[~small] + expected[~small]
        )
        likelihood_statistic = float(2 * np.sum(terms))
        likelihood_p = float(stats.chi2.sf(likelihood_statistic, pearson.dof))
    if (not np.isfinite(expected).all() or not np.isfinite(contributions).all()
            or not isfinite(float(pearson.statistic)) or not isfinite(float(pearson.pvalue))
            or not isfinite(likelihood_statistic) or likelihood_statistic < 0
            or not isfinite(likelihood_p)):
        raise ValueError("chi-square statistics and expected counts must be finite")
    minimum = float(np.min(expected))
    methods = (
        ChiSquareMethod("Pearson", float(pearson.statistic),
                        float(pearson.pvalue) if minimum >= 1 else None),
        ChiSquareMethod("Likelihood Ratio", likelihood_statistic,
                        likelihood_p if minimum >= 1 else None),
    )
    return ChiSquareResult(
        row_name, column_name, row_names, column_names, tuple(counts),
        tuple(tuple(float(value) for value in row) for row in expected),
        tuple(tuple(float(value) for value in row) for row in contributions),
        tuple(sum(row) for row in counts),
        tuple(sum(row[i] for row in counts) for i in range(array.shape[1])),
        total, int(pearson.dof), float(confidence_level),
        methods, minimum, int(np.count_nonzero(expected < 5)),
    )
