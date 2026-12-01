"""Ordered grouping shared by analyses and plots."""

from math import isfinite
from numbers import Real
from typing import Iterable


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
