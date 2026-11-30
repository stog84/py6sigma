"""Pearson and Spearman correlation analysis."""

from dataclasses import dataclass
from itertools import combinations
from math import isclose, isfinite
from typing import Literal

import numpy as np
from scipy import stats

from ._hypothesis import conclusion_heading

def _describe_sample_correlation(coefficient: float, relation: str) -> str:
    magnitude = abs(coefficient)
    if coefficient == 0:
        return f"zero observed {relation} correlation"
    direction = "positive" if coefficient > 0 else "negative"
    if isclose(magnitude, 1.0, rel_tol=0, abs_tol=4e-15):
        strength = "perfect or near-perfect"
    elif magnitude >= 0.8:
        strength = "strong"
    elif magnitude >= 0.2:
        strength = ""
    else:
        strength = "weak"
    return " ".join(part for part in (strength, direction, relation, "correlation") if part)


@dataclass(frozen=True)
class CorrelationPair:
    name1: str
    name2: str
    coefficient: float
    p_value: float
    confidence_interval: tuple[float, float] | None


@dataclass(frozen=True)
class CorrelationResult:
    method: Literal["pearson", "spearman"]
    n: int
    confidence_level: float
    pairs: tuple[CorrelationPair, ...]

    def __str__(self) -> str:
        method = self.method.capitalize()
        relation = "linear" if self.method == "pearson" else "rank"
        lines = [
            f"{method} Correlation Analysis", "",
            "Method",
            f"{method} correlation measures {relation} association between paired observations.",
            "P-values are two-sided.",
        ]
        if self.method == "pearson":
            lines.append("Inference assumes independent pairs from a bivariate normal population.")
        else:
            lines.append("P-values use a t approximation; confidence intervals use the Bonett-Wright adjustment.")
            lines.append("Inference assumes independent pairs; small samples and ties can affect accuracy.")
        if len(self.pairs) > 1:
            lines.append("P-values and confidence intervals are individual and not adjusted for multiple comparisons.")
        alpha = 1 - self.confidence_level
        lines.extend((
            "",
            "Test",
            "Null hypothesis         Population correlation = 0",
            "Alternative hypothesis  Population correlation != 0",
            f"Significance level      Alpha = {alpha:g}",
            f"Pairs of observations   {self.n}",
        ))
        for pair in self.pairs:
            p = "<0.001" if pair.p_value < 0.0005 else f"{pair.p_value:.3f}"
            if pair.confidence_interval is None:
                interval = "unavailable (requires more than 3 pairs and |r| distinguishable from 1)"
            else:
                lower, upper = pair.confidence_interval
                interval = f"({lower:.4f}, {upper:.4f})"
            if pair.p_value <= alpha:
                conclusion = (
                    f"{pair.name1} has a statistically significant {relation} association with {pair.name2}."
                )
            else:
                conclusion = (
                    f"There is insufficient evidence of a {relation} association "
                    f"between {pair.name1} and {pair.name2}."
                )
            lines.extend((
                "",
                f"{pair.name1} vs {pair.name2}",
                f"Correlation = {pair.coefficient:.4f}  P-Value  {p}",
                f"{100 * self.confidence_level:g}% CI = {interval}",
                f"Observed sample association: {_describe_sample_correlation(pair.coefficient, relation)}.",
                f"{conclusion_heading(self.confidence_level)}: {conclusion}",
            ))
        lines.extend(("", "Attention: correlation alone does not establish causation."))
        return "\n".join(lines)


def calculate_correlation(
    variables: list[tuple[str, np.ndarray]],
    method: Literal["pearson", "spearman"],
    confidence_level: float,
) -> CorrelationResult:
    n = len(variables[0][1])
    pairs = []
    for (name1, first), (name2, second) in combinations(variables, 2):
        if method == "pearson":
            result = stats.pearsonr(first, second)
        else:
            result = stats.spearmanr(first, second)
        coefficient, p_value = float(result.statistic), float(result.pvalue)
        if not isfinite(coefficient) or not isfinite(p_value):
            raise ValueError(f"correlation and p-value for {name1} and {name2} must be finite")
        interval = None
        if n > 3 and not isclose(abs(coefficient), 1.0, rel_tol=0, abs_tol=4e-15):
            z = np.arctanh(coefficient)
            multiplier = 1 + coefficient**2 / 2 if method == "spearman" else 1
            standard_error = np.sqrt(multiplier / (n - 3))
            margin = stats.norm.isf((1 - confidence_level) / 2) * standard_error
            interval = (float(np.tanh(z - margin)), float(np.tanh(z + margin)))
        pairs.append(CorrelationPair(name1, name2, coefficient, p_value, interval))
    return CorrelationResult(method, n, confidence_level, tuple(pairs))
