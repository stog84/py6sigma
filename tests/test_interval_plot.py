import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

import py6sigma


def intervals(ax):
    return np.asarray(ax.containers[0].lines[2][0].get_segments())


def test_grouped_intervals_use_separate_t_distributions_and_supplied_axes():
    data = [1, 2, 4, 10, 14, 18, 22]
    fig, ax = plt.subplots()
    result = py6sigma.Analysis(data).interval_plot(
        ax=ax, groups=["A"] * 3 + ["B"] * 4, name="Time", group_name="Team"
    )
    assert result is ax
    expected = []
    for position, sample in enumerate(([1, 2, 4], [10, 14, 18, 22]), start=1):
        mean = np.mean(sample)
        margin = stats.t.ppf(0.975, len(sample) - 1) * np.std(sample, ddof=1) / np.sqrt(len(sample))
        expected.append([[position, mean - margin], [position, mean + margin]])
    np.testing.assert_allclose(intervals(ax), expected)
    assert [text.get_text() for text in ax.texts] == ["2.33333", "16"]
    np.testing.assert_allclose([text.xy for text in ax.texts], [[1, 7 / 3], [2, 16]])
    fig.canvas.draw()
    bounds = ax.get_window_extent()
    for text in ax.texts:
        label = text.get_window_extent(fig.canvas.get_renderer())
        assert bounds.contains(label.x0, label.y0) and bounds.contains(label.x1, label.y1)
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["A", "B"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Team", "Time")
    assert "Individual 95% CIs" in ax.get_title()
    plt.close(fig)


def test_mapping_bonferroni_and_unequal_sample_sizes():
    samples = {"first": [1, 2, 4], "second": [10, 14, 18, 22]}
    ax = py6sigma.interval_plot(samples, confidence_level=0.9, bonferroni=True)
    segments = intervals(ax)
    for position, sample in enumerate(samples.values(), start=1):
        margin = stats.t.isf(0.1 / 4, len(sample) - 1) * np.std(sample, ddof=1) / np.sqrt(len(sample))
        np.testing.assert_allclose(segments[position - 1, :, 1], [np.mean(sample) - margin, np.mean(sample) + margin])
    assert "Bonferroni simultaneous 90%" in ax.get_title()
    plt.close(ax.figure)


def test_pooled_intervals_match_existing_anova_plot():
    data = [1, 3, 5, 6, 8, 12, 14]
    groups = ["A"] * 3 + ["B"] * 4
    analysis = py6sigma.Analysis(data)
    ax = analysis.interval_plot(groups=groups, pooled=True)
    anova_ax = analysis.one_way_anova(groups).mean_interval_plot()
    np.testing.assert_allclose(intervals(ax)[:, :, 1], intervals(anova_ax)[:, :, 0])
    assert "pooled StDev" in ax.get_title()
    plt.close(ax.figure)
    plt.close(anova_ax.figure)


def test_pooled_intervals_can_include_singleton_group():
    ax = py6sigma.interval_plot({"A": [1], "B": [2, 4, 6]}, pooled=True)
    assert len(intervals(ax)) == 2
    assert intervals(ax)[0, 0, 1] < 1 < intervals(ax)[0, 1, 1]
    plt.close(ax.figure)


def test_zero_variation_warns_and_shows_collapsed_interval():
    with pytest.warns(RuntimeWarning, match="interval collapses"):
        ax = py6sigma.interval_plot([2, 2, 2])
    np.testing.assert_allclose(intervals(ax)[0, :, 1], [2, 2])
    plt.close(ax.figure)


@pytest.mark.parametrize("pooled", [False, True])
def test_small_scale_variation_is_not_lost(pooled):
    samples = {"A": [1, 2, 4], "B": [2, 5, 6]}
    reference = py6sigma.interval_plot(samples, pooled=pooled)
    scaled = py6sigma.interval_plot(
        {name: [value * 1e-300 for value in values] for name, values in samples.items()},
        pooled=pooled,
    )
    np.testing.assert_allclose(intervals(scaled)[:, :, 1] / 1e-300, intervals(reference)[:, :, 1])
    plt.close(reference.figure)
    plt.close(scaled.figure)


@pytest.mark.parametrize("data, kwargs", [
    ([], {}),
    ([1, float("nan")], {}),
    ([[1, 2]], {}),
    ([1], {}),
    ([1, 2], {"groups": ["A"]}),
    ([1, 2, 3], {"groups": ["A", "A", "B"]}),
    ({}, {}),
    ({"A": [1, 2]}, {"groups": ["A", "A"]}),
    ({"A": [1], "B": [2]}, {"pooled": True}),
    ([1, 2], {"confidence_level": 1}),
    ([1, 2], {"confidence_level": True}),
    ([1, 2], {"pooled": 1}),
    ([1, 2], {"bonferroni": 1}),
    ([1, 2], {"name": ""}),
    ([1, 2, 3, 4], {"groups": [1, 1, "1", "1"]}),
])
def test_invalid_inputs(data, kwargs):
    with pytest.raises(ValueError):
        py6sigma.interval_plot(data, **kwargs)
