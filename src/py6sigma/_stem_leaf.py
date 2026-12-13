"""Text-based stem-and-leaf displays."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import isfinite
from numbers import Integral, Real
from typing import Iterable

import numpy as np

from ._chart_common import _validate_name


@dataclass(frozen=True)
class StemLeafRow:
    depth: str
    stem: str
    leaves: str


@dataclass(frozen=True)
class StemLeafResult:
    name: str
    n: int
    leaf_unit: float
    split: int
    rows: tuple[StemLeafRow, ...]

    def __str__(self) -> str:
        depth_width = max(len(row.depth) for row in self.rows)
        stem_width = max(len(row.stem) for row in self.rows)
        lines = [
            f"Stem-and-leaf of {self.name}  N = {self.n}",
            f"Leaf Unit = {self.leaf_unit:g}", "",
        ]
        lines.extend(
            f"{row.depth:>{depth_width}}  {row.stem:>{stem_width}}  {row.leaves}".rstrip()
            for row in self.rows
        )
        return "\n".join(lines)


def stem_leaf_plot(
    data: Iterable[float], *, leaf_unit: float | None = None,
    split: int = 1, name: str = "Data",
) -> StemLeafResult:
    """Return a stem-and-leaf display with cumulative depths."""
    _validate_name(name)
    if isinstance(split, (bool, np.bool_)) or not isinstance(split, Integral) or split not in (1, 2, 5):
        raise ValueError("split must be 1, 2, or 5 rows per stem")
    values = np.asarray(list(data), dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("data must be a non-empty one-dimensional sequence of finite numbers")
    if leaf_unit is not None and (
        isinstance(leaf_unit, (bool, np.bool_)) or not isinstance(leaf_unit, Real)
        or not isfinite(leaf_unit) or leaf_unit <= 0
    ):
        raise ValueError("leaf_unit must be a positive, finite power of 10")

    with localcontext() as context:
        context.prec = 800
        ordered = sorted(Decimal(str(float(value))) for value in values)
        spread = ordered[-1] - ordered[0]
        if leaf_unit is None:
            exponent = spread.adjusted() - 1 if spread else ordered[0].as_tuple().exponent
            unit = Decimal(1).scaleb(exponent)
        else:
            unit = Decimal(str(leaf_unit)).normalize()
            if unit.as_tuple().digits != (1,):
                raise ValueError("leaf_unit must be a positive, finite power of 10")
        unit_float = float(unit)
        if not isfinite(unit_float) or unit_float <= 0:
            raise ValueError("leaf_unit cannot be represented as a finite positive float")

        per_row = 10 // split

        def locate(value: Decimal) -> tuple[int, int]:
            digits = int(abs(value) / unit)
            stem, leaf = divmod(digits, 10)
            segment = leaf // per_row
            index = stem * split + segment
            return (-index - 1 if value < 0 else index), leaf

        grouped: dict[int, list[int]] = {}
        for value in ordered:
            index, leaf = locate(value)
            grouped.setdefault(index, []).append(leaf)
        minimum, maximum = min(grouped), max(grouped)
        if maximum - minimum + 1 > 500:
            raise ValueError("display would exceed 500 rows; use a larger leaf_unit or smaller split")
        middle = len(ordered) // 2
        median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        median_row, _ = locate(median)
        preceding = 0
        rows = []
        for index in range(minimum, maximum + 1):
            leaves = grouped.get(index, [])
            count = len(leaves)
            if index < median_row:
                depth = str(preceding + count)
            elif index == median_row:
                depth = f"({count})"
            else:
                depth = str(len(ordered) - preceding)
            stem_number = ((-index - 1) if index < 0 else index) // split
            stem = f"-{stem_number}" if index < 0 else str(stem_number)
            leaves_text = "".join(str(leaf) for leaf in sorted(leaves, reverse=index < 0))
            rows.append(StemLeafRow(depth, stem, leaves_text))
            preceding += count
    return StemLeafResult(name, len(ordered), unit_float, int(split), tuple(rows))
