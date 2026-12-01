"""Normal capability calculations and individual-measurement analysis plots."""

from dataclasses import dataclass
from typing import Literal
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy import stats

from ._control_charts import _D2_TWO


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


def calculate_capability(
    data: np.ndarray, lsl: float | None, usl: float | None
) -> CapabilityResult:
    if data.size < 2:
        raise ValueError("at least 2 observations are required")
    if np.ptp(data) == 0:
        raise ValueError("data must not be constant")
    if lsl is None and usl is None:
        raise ValueError("at least one specification limit is required")
    if any(limit is not None and not np.isfinite(limit) for limit in (lsl, usl)):
        raise ValueError("specification limits must be finite")
    if lsl is not None and usl is not None and lsl >= usl:
        raise ValueError("lsl must be less than usl")

    mean = float(np.mean(data))
    std_overall = float(np.std(data, ddof=1))
    std_within = float(np.mean(np.abs(np.diff(data))) / _D2_TWO)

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
    below = float(np.mean(data < lsl) * 1_000_000) if lsl is not None else None
    above = float(np.mean(data > usl) * 1_000_000) if usl is not None else None
    return CapabilityResult(
        float(lsl) if lsl is not None else None,
        float(usl) if usl is not None else None,
        int(data.size), mean, std_within, std_overall,
        cp, cpl, cpu, cpk, pp, ppl, ppu, ppk,
        performance(below, above), expected(std_within), expected(std_overall),
    )


def capability_analysis_normal(
    data: np.ndarray,
    result: CapabilityResult,
    *,
    name: str | None = None,
    bins: int | Literal["auto"] = "auto",
) -> Figure:
    figure = plt.figure(figsize=(12, 8), layout="constrained")
    grid = figure.add_gridspec(2, 3, width_ratios=(1.35, 2.8, 1.35), height_ratios=(3, 0.9))
    process = figure.add_subplot(grid[0, 0])
    ax = figure.add_subplot(grid[0, 1])
    capability = figure.add_subplot(grid[0, 2])
    performance_grid = grid[1, :].subgridspec(1, 3)
    performance_axes = [figure.add_subplot(performance_grid[0, i]) for i in range(3)]
    title = f"Process Capability of {name}" if name else "Process Capability"
    figure.suptitle(title, fontsize=16)
    ax.hist(data, bins=bins, density=True, color="#b8bec7", edgecolor="#555555")
    limits = [limit for limit in (result.lsl, result.usl) if limit is not None]
    lo = min(float(np.min(data)), result.mean - 4 * result.std_overall,
             result.mean - 4 * result.std_within, *limits)
    hi = max(float(np.max(data)), result.mean + 4 * result.std_overall,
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


CapabilityPerformance.__module__ = "py6sigma.analysis"
CapabilityResult.__module__ = "py6sigma.analysis"
