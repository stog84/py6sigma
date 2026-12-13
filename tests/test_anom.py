import matplotlib

matplotlib.use("Agg")

from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import stats

import py6sigma


def test_unequal_sizes_use_weighted_mean_and_sidak_limits():
    values = [1, 2, 4, 6, 8, 12, 14, 20, 22]
    groups = ["A"] * 3 + ["B"] * 4 + ["C"] * 2
    result = py6sigma.Analysis(values).one_way_anom(groups, name="Time", group_name="Team")
    samples = [values[:3], values[3:7], values[7:]]
    pooled = np.sqrt(sum(sum((np.asarray(s) - np.mean(s)) ** 2) for s in samples) / 6)
    h = stats.t.isf((1 - 0.95 ** (1 / 3)) / 2, 6)
    assert result.grand_mean == pytest.approx(np.mean(values))
    assert result.pooled_std_dev == pytest.approx(pooled)
    assert result.critical_value == pytest.approx(h)
    for group, sample in zip(result.groups, samples):
        margin = h * pooled * np.sqrt((len(values) - len(sample)) / (len(values) * len(sample)))
        assert group.mean == pytest.approx(np.mean(sample))
        assert group.lower_decision_limit == pytest.approx(np.mean(values) - margin)
        assert group.upper_decision_limit == pytest.approx(np.mean(values) + margin)
        assert group.signal == (abs(np.mean(sample) - np.mean(values)) > margin)
    assert [group.signal for group in result.groups] == [True, False, True]
    assert "Sidak-type" in str(result)
    assert "H0:" in str(result) and "Ha:" in str(result)
    assert "alpha = 0.05" in str(result)


def test_two_equal_groups_agree_with_two_sample_t_test():
    a, b = [1, 2, 3, 4], [6, 7, 8, 9]
    result = py6sigma.one_way_anom(a + b, ["A"] * 4 + ["B"] * 4)
    assert result.critical_value == pytest.approx(stats.t.isf(0.025, 6))
    assert all(group.signal for group in result.groups)
    assert stats.ttest_ind(a, b, equal_var=True).pvalue < 0.05
    assert result.critical_value_uncertainty == 0


@pytest.mark.parametrize(("groups", "df", "reference"), [(3, 6, 3.07), (4, 4, 3.89)])
def test_balanced_critical_value_matches_published_anom_table(groups, df, reference):
    # Published 0.05 table: https://pmean.com/posts/anom-table-part-1/
    from py6sigma._anom import _balanced_critical_value

    critical, uncertainty = _balanced_critical_value(groups, df, 0.05)
    assert critical == pytest.approx(reference, abs=0.005)
    assert 0 < uncertainty <= 0.001


def test_balanced_plot_and_report():
    result = py6sigma.one_way_anom(
        [0, 1, 2, 2, 3, 4, 8, 9, 10], ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    )
    assert result.critical_value_method == "balanced ANOM, numerical integration"
    assert [group.signal for group in result.groups] == [True, False, True]
    assert "numerical uncertainty" in str(result)
    fig, ax = plt.subplots()
    assert result.plot(ax) is ax
    assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B", "C"]
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [g.upper_decision_limit for g in result.groups])
    np.testing.assert_allclose(ax.lines[2].get_ydata(), [g.lower_decision_limit for g in result.groups])
    assert [text.get_text() for text in ax.texts[-3:]] == [
        f"{result.groups[-1].upper_decision_limit:.6g}",
        f"{result.groups[-1].lower_decision_limit:.6g}",
        f"{result.grand_mean:.6g}",
    ]
    assert [text.xy[0] for text in ax.texts[-3:]] == [1, 1, 1]
    assert all(text.get_bbox_patch() is None for text in ax.texts[-3:])
    assert len(ax.collections) == 1
    plt.close(fig)


def test_unequal_plot_labels_final_group_decision_limits_outside_axes():
    result = py6sigma.one_way_anom(
        [1, 2, 4, 6, 8, 12, 14, 20, 22], ["A"] * 3 + ["B"] * 4 + ["C"] * 2
    )
    ax = result.plot()
    labels = ax.texts[len(result.groups):]
    assert [text.get_text() for text in labels] == [
        f"{result.groups[-1].upper_decision_limit:.6g}",
        f"{result.groups[-1].lower_decision_limit:.6g}",
        f"{result.grand_mean:.6g}",
    ]
    assert [text.xy for text in labels] == [
        (1, result.groups[-1].upper_decision_limit),
        (1, result.groups[-1].lower_decision_limit),
        (1, result.grand_mean),
    ]
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    axes_right = ax.get_window_extent(renderer).x1
    assert all(axes_right < text.get_window_extent(renderer).x0
               and text.get_window_extent(renderer).x1 <= ax.figure.bbox.x1
               and text.get_bbox_patch() is None for text in labels)
    plt.close(ax.figure)


def test_balanced_outside_standard_alpha_range_uses_sidak_approximation():
    result = py6sigma.one_way_anom([1, 2, 2, 3, 3, 4], ["A", "A", "B", "B", "C", "C"],
                                  significance_level=0.2)
    assert result.critical_value == pytest.approx(stats.t.isf((1 - 0.8 ** (1 / 3)) / 2, 3))


def test_balanced_decision_close_to_numerical_limit_is_not_reported(monkeypatch):
    import py6sigma._anom as anom

    data = [0, 1, 2, 2, 3, 4, 8, 9, 10]
    h = abs(1 - np.mean(data)) / np.sqrt(2 / 9)
    monkeypatch.setattr(anom, "_balanced_critical_value", Mock(return_value=(h, 0.001)))
    with pytest.raises(RuntimeError, match="too close"):
        py6sigma.one_way_anom(data, ["A"] * 3 + ["B"] * 3 + ["C"] * 3)


@pytest.mark.parametrize(("data", "groups", "kwargs"), [
    ([], [], {}),
    ([1, 2], ["A"], {}),
    ([1, 2], ["A", "A"], {}),
    ([1, 2], ["A", "B"], {}),
    ([1, 1, 2, 2], ["A", "A", "B", "B"], {}),
    ([1, np.nan, 2], ["A", "A", "B"], {}),
    ([1, 2, 3], ["A", "A", "B"], {"significance_level": True}),
    ([1, 2, 3], ["A", "A", "B"], {"significance_level": 0}),
    ([1, 2, 3], ["A", "A", "B"], {"name": ""}),
    ([1, 2, 3, 4], [1, 1, "1", "1"], {}),
])
def test_invalid_inputs(data, groups, kwargs):
    with pytest.raises(ValueError):
        py6sigma.one_way_anom(data, groups, **kwargs)


def test_small_scale_data_preserves_decisions():
    data = [1, 2, 4, 6, 8, 12, 14]
    groups = ["A"] * 3 + ["B"] * 4
    reference = py6sigma.one_way_anom(data, groups)
    scaled = py6sigma.one_way_anom([v * 1e-300 for v in data], groups)
    assert [g.signal for g in scaled.groups] == [g.signal for g in reference.groups]
    assert scaled.pooled_std_dev / 1e-300 == pytest.approx(reference.pooled_std_dev)
