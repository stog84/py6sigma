"""Presentation and baseline checks shared by control chart families."""

from typing import Mapping

from matplotlib.axes import Axes


def _plot_control_series(
    ax: Axes,
    indices: tuple[int, ...],
    points: tuple[float, ...],
    centers: tuple[float, ...],
    lowers: tuple[float, ...],
    uppers: tuple[float, ...],
    signals: tuple[int, ...],
    *,
    signal_labels: Mapping[int, str] | None = None,
    center_label: str = "CL",
) -> None:
    ax.plot(indices, points, marker="o", markersize=4, color="#345b9a", linewidth=1)
    for values, label, color in (
        (uppers, "UCL", "#bd3d37"), (centers, "CL", "#3b7d46"), (lowers, "LCL", "#bd3d37"),
    ):
        constant = len(set(values)) == 1
        style = "--" if label != "CL" else "-"
        if constant:
            ax.axhline(values[0], color=color, linewidth=1, linestyle=style)
        else:
            ax.plot(indices, values, color=color, linewidth=1, linestyle=style, drawstyle="steps-mid")
        suffix = "" if constant else " (last)"
        display_label = center_label if label == "CL" else label
        ax.text(1.01, values[-1], f"{display_label}{suffix} = {values[-1]:.5g}",
                transform=ax.get_yaxis_transform(), va="center", fontsize="small")
    failures = set(signals)
    signal_x = [i for i in indices if i in failures]
    signal_y = [v for i, v in zip(indices, points) if i in failures]
    if signal_x:
        ax.scatter(signal_x, signal_y, color="#bd3d37", marker="s", s=32, zorder=4)
        for x, y in zip(signal_x, signal_y):
            ax.annotate("1" if signal_labels is None else signal_labels[x],
                        (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", color="#bd3d37", fontsize="small")


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name:
        raise ValueError("name must be a non-empty single-line string")


def _warnings(count: int, *, subgroups: bool) -> list[str]:
    if count < 25:
        return [
            f"Only {count} {'subgroups' if subgroups else 'observations'} were used to estimate limits. "
            "Treat these limits as preliminary; collect more baseline data."
        ]
    return []
