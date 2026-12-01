import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from py6sigma import Analysis, pareto_chart, scatter_plot


def test_scatter_plot_paired_coordinates_and_supplied_axes():
    fig, ax = plt.subplots()
    assert scatter_plot([3, 1, 2], [30, 10, 20], x_name="Input", y_name="Output", ax=ax) is ax
    fig.canvas.draw()
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[3, 30], [1, 10], [2, 20]])
    assert not ax.lines
    assert ax.get_title() == "Scatterplot of Output vs Input"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Input", "Output")
    plt.close(fig)


def test_scatter_plot_groups_and_regression():
    ax = scatter_plot([1, 1, 3, 3], [3, 10, 7, 14],
                      groups=["B", "A", "B", "A"], group_name="Team", regression=True)
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[1, 3], [3, 7]])
    np.testing.assert_allclose(ax.collections[1].get_offsets(), [[1, 10], [3, 14]])
    assert ax.lines[0].get_ydata() == pytest.approx([3, 7])
    assert ax.lines[1].get_ydata() == pytest.approx([10, 14])
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["B", "A"]
    assert ax.get_legend().get_title().get_text() == "Team"
    plt.close(ax.figure)


@pytest.mark.parametrize("x,y,kwargs", [
    ([], [], {}),
    ([1, 2], [1], {}),
    ([[1, 2]], [[3, 4]], {}),
    ([1, float("nan")], [2, 3], {}),
    ([1, 2], [3, float("inf")], {}),
    ([1, 2], [3, 4], {"groups": ["A"]}),
    ([1, 2], [3, 4], {"groups": ["A", None]}),
    ([1], [3], {"regression": True}),
    ([1, 1], [3, 4], {"regression": True}),
    ([1, 2], [3, 4], {"groups": ["A", "B"], "regression": True}),
    ([1, 2], [3, 4], {"regression": 1}),
])
def test_scatter_plot_rejects_invalid_input(x, y, kwargs):
    with pytest.raises(ValueError):
        scatter_plot(x, y, **kwargs)


def test_pareto_chart_counts_percentages_and_raw_data():
    ax = pareto_chart(["Scratch", "Peel", "Scratch", "Smudge", "Peel", "Scratch"],
                      combine_after=None, name="Defects")
    ax.figure.canvas.draw()
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["Scratch", "Peel", "Smudge"]
    assert [bar.get_height() for bar in ax.patches] == [3, 2, 1]
    assert ax.figure.axes[1].lines[0].get_ydata() == pytest.approx([50, 83.333333, 100])
    assert ax.get_title() == "Pareto Chart of Defects"
    assert [text.get_text() for text in ax.texts[:3]] == ["3", "2", "1"]
    plt.close(ax.figure)


def test_pareto_chart_summarized_data_and_strict_threshold():
    fig, ax = plt.subplots()
    result = pareto_chart(
        ["A", "B", "A", "C", "D", "E"],
        [25, 30, 15, 20, 5, 5],
        combine_after=0.9,
        ax=ax,
    )
    assert result is ax
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["A", "B", "C", "D", "Other"]
    assert [bar.get_height() for bar in ax.patches] == [40, 30, 20, 5, 5]
    assert fig.axes[1].lines[0].get_ydata() == pytest.approx([40, 70, 90, 95, 100])
    plt.close(fig)


def test_pareto_chart_other_is_last_and_distinct():
    ax = pareto_chart({"Other": 50, "A": 10, "B": 10, "C": 10, "D": 10, "E": 10},
                      combine_after=50)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["Other", "A", "Other (combined)"]
    assert [bar.get_height() for bar in ax.patches] == [50, 10, 40]
    plt.close(ax.figure)


@pytest.mark.parametrize("data,frequencies,threshold", [
    ([], None, 95),
    (["A", "B"], [1], 95),
    (["A"], [0], 95),
    (["A"], [-1], 95),
    (["A"], [1.5], 95),
    (["A"], [float("nan")], 95),
    ([None], None, 95),
    ([""], None, 95),
    ([float("inf")], None, 95),
    ({"A": 1}, [1], 95),
    (["A"], None, 0),
    (["A"], None, 101),
    (["A"], None, True),
])
def test_pareto_chart_rejects_invalid_input(data, frequencies, threshold):
    with pytest.raises(ValueError):
        pareto_chart(data, frequencies, combine_after=threshold)


def test_boxplot_uses_minitab_quartiles():
    ax = Analysis([0, 2, 4, 6, 8, 10, 12, 14, 16, 24]).boxplot(name="Measurements")
    ax.figure.canvas.draw()
    vertices = ax.patches[0].get_path().vertices
    assert vertices[:, 1].min() == pytest.approx(3.5)
    assert vertices[:, 1].max() == pytest.approx(14.5)
    assert ax.lines[4].get_ydata() == pytest.approx([9, 9])
    assert ax.get_title() == "Boxplot of Measurements"
    plt.close(ax.figure)


def test_boxplot_whiskers_and_outliers_with_zero_iqr():
    ax = Analysis([1] * 9 + [0]).boxplot()
    assert ax.lines[0].get_ydata() == pytest.approx([1, 1])
    assert ax.lines[1].get_ydata() == pytest.approx([1, 1])
    assert ax.lines[5].get_ydata() == pytest.approx([0])
    assert ax.lines[5].get_marker() == "*"
    plt.close(ax.figure)


def test_boxplot_includes_whisker_boundary():
    # Q1 = 1, Q3 = 3, so the upper fence is exactly 6.
    ax = Analysis([1, 1, 1, 2, 2, 3, 3, 3, 6]).boxplot()
    assert ax.lines[1].get_ydata() == pytest.approx([3, 6])
    assert len(ax.lines[5].get_ydata()) == 0
    plt.close(ax.figure)


def test_boxplot_groups_preserve_alignment_and_order():
    ax = Analysis([10, 1, 20, 2, 30, 3]).boxplot(
        name="TAT", groups=["B", "A", "B", "A", "B", "A"], group_name="Team"
    )
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["B", "A"]
    assert ax.lines[4].get_ydata() == pytest.approx([20, 20])
    assert ax.lines[10].get_ydata() == pytest.approx([2, 2])
    assert ax.get_xlabel() == "Team"
    plt.close(ax.figure)


def test_boxplot_reference_lines():
    ax = Analysis([1, 2, 3, 4]).boxplot(reference_lines=[0, 40])
    assert ax.lines[-2].get_ydata() == [0, 0]
    assert ax.lines[-1].get_ydata() == [40, 40]
    assert ax.get_ylim()[0] <= 0
    assert ax.get_ylim()[1] >= 40
    plt.close(ax.figure)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "40"])
def test_boxplot_rejects_invalid_reference_lines(value):
    with pytest.raises(ValueError):
        Analysis([1, 2]).boxplot(reference_lines=[value])


@pytest.mark.parametrize("groups", [["A"], ["A", None], ["A", ""], ["A", float("nan")]])
def test_boxplot_rejects_invalid_groups(groups):
    with pytest.raises(ValueError):
        Analysis([1, 2]).boxplot(groups=groups)
