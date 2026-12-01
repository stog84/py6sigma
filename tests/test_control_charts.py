import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.text import Annotation
import numpy as np
import pytest
from scipy.stats import chi
from scipy import stats

from py6sigma import (
    Analysis, AttributeControlChartResult, ControlChartResult, c_chart, i_mr_chart, np_chart, p_chart, u_chart,
    xbar_r_chart, xbar_s_chart,
)
from py6sigma._control_charts import _panel


def test_i_mr_chart_limits_and_original_observation_indices():
    result = i_mr_chart([10, 12, 11, 13, 12], name="Temperature")
    assert isinstance(result, ControlChartResult)
    assert result.mean == pytest.approx(11.6)
    sigma = 0.75 * math.sqrt(math.pi)
    assert result.sigma_within == pytest.approx(sigma, rel=1e-12)
    assert result.location.points == (10, 12, 11, 13, 12)
    assert result.location.indices == (1, 2, 3, 4, 5)
    assert result.variation.points == (2, 1, 2, 1)
    assert result.variation.indices == (2, 3, 4, 5)
    assert result.location.lower_control_limit == pytest.approx(11.6 - 3 * sigma, rel=1e-12)
    assert result.location.upper_control_limit == pytest.approx(11.6 + 3 * sigma, rel=1e-12)
    assert result.variation.center_line == 1.5
    assert result.variation.lower_control_limit == 0
    assert result.variation.upper_control_limit == pytest.approx(
        1.5 + 2.25 * math.sqrt(2 * math.pi - 4), rel=1e-12,
    )
    assert not result.location.out_of_control and not result.variation.out_of_control
    assert "does not prove" in str(result)
    assert "preliminary" in str(result)
    assert Analysis([10, 12, 11, 13, 12]).i_mr_chart(name="Temperature") == result


def test_xbar_r_chart_limits_and_flat_subgroup_order():
    rows = [[9, 10, 11], [10, 11, 12], [8, 9, 10]]
    result = xbar_r_chart(rows, sigma_method="rbar")
    assert result.n == 9 and result.subgroup_size == 3
    assert result.location.points == (10, 11, 9)
    assert result.variation.points == (2, 2, 2)
    assert result.sigma_within == pytest.approx(1.18133490845)
    assert result.location.center_line == 10
    assert result.location.lower_control_limit == pytest.approx(7.95386791782)
    assert result.location.upper_control_limit == pytest.approx(12.0461320822)
    assert result.variation.lower_control_limit == 0
    assert result.variation.upper_control_limit == pytest.approx(5.14849379799)
    flat = np.asarray(rows).ravel()
    assert xbar_r_chart(flat, subgroup_size=3, sigma_method="rbar") == result
    assert Analysis(flat).xbar_r_chart(3, sigma_method="rbar") == result


@pytest.mark.parametrize("size", [2, 3, 10, 30])
def test_xbar_s_chart_uses_sample_stdev_and_c4_unbiasing(size):
    rows = np.array([np.arange(size) * scale + offset for scale, offset in [(1, 8), (2, 9), (1, 10)]])
    result = xbar_s_chart(rows, sigma_method="sbar")
    expected_s = np.std(rows, axis=1, ddof=1)
    c4 = stats.chi.mean(size - 1) / math.sqrt(size - 1)
    sigma = expected_s.mean() / c4
    expected_mean = rows.mean()
    assert result.sigma_within == pytest.approx(sigma)
    assert result.variation.points == pytest.approx(expected_s)
    assert result.variation.center_line == pytest.approx(expected_s.mean())
    assert result.variation.lower_control_limit == pytest.approx(max(0, (c4 - 3 * math.sqrt(1 - c4**2)) * sigma))
    assert result.variation.upper_control_limit == pytest.approx((c4 + 3 * math.sqrt(1 - c4**2)) * sigma)
    assert result.location.lower_control_limit == pytest.approx(expected_mean - 3 * sigma / math.sqrt(size))
    assert result.location.upper_control_limit == pytest.approx(expected_mean + 3 * sigma / math.sqrt(size))
    assert Analysis(rows.ravel()).xbar_s_chart(size, sigma_method="sbar") == result


def test_control_chart_signals_and_variation_first_interpretation():
    individuals = i_mr_chart([10, 11] * 20 + [25])
    assert individuals.location.out_of_control == (41,)
    assert individuals.variation.out_of_control == (41,)
    assert "Investigate process variation before interpreting the I limits" in str(individuals)
    for chart in (xbar_r_chart, xbar_s_chart):
        dispersion = chart([[9, 10, 11]] * 30 + [[0, 10, 20]])
        assert not dispersion.location.out_of_control
        assert dispersion.variation.out_of_control == (31,)
        shifted = chart([[9, 10, 11]] * 30 + [[19, 20, 21]])
        assert shifted.location.out_of_control == (31,)
        assert not shifted.variation.out_of_control


def test_control_chart_test_one_boundary_is_strict():
    from py6sigma._control_charts import _panel

    panel = _panel("I", np.array([-3.01, -3, 0, 3, 3.01]), 1, 0.0, 1.0)
    assert panel.out_of_control == (1, 5)


@pytest.mark.parametrize("chart", [i_mr_chart, xbar_r_chart, xbar_s_chart])
def test_control_chart_plot_uses_calculated_limits_and_signals(chart):
    result = (chart([10, 11] * 20 + [25]) if chart is i_mr_chart else
              chart([[9, 10, 11]] * 30 + [[19, 20, 21]]))
    figure = result.plot()
    try:
        assert len(figure.axes) == 2
        for ax, panel in zip(figure.axes, (result.location, result.variation)):
            assert ax.lines[0].get_xdata() == pytest.approx(panel.indices)
            assert ax.lines[0].get_ydata() == pytest.approx(panel.points)
            for line, expected in zip(ax.lines[1:], [
                panel.upper_control_limit, panel.center_line, panel.lower_control_limit,
            ]):
                assert line.get_ydata() == pytest.approx([expected, expected])
            if panel.out_of_control:
                offsets = np.asarray(ax.collections[0].get_offsets())
                assert offsets[:, 0] == pytest.approx(panel.out_of_control)
        assert figure.axes[-1].get_xlabel() == ("Observation" if chart is i_mr_chart else "Subgroup")
        figure.canvas.draw()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("data", [[], [1], [1, 1], [1, float("nan")], [[1, 2], [3, 4]],
                                     [-1e308, 1e308]])
def test_i_mr_chart_rejects_unusable_data(data):
    with pytest.raises(ValueError):
        i_mr_chart(data)


@pytest.mark.parametrize("chart", [xbar_r_chart, xbar_s_chart])
@pytest.mark.parametrize("data,kwargs", [
    ([], {}), ([[1, 2, 3]], {}), ([[1], [2]], {}),
    ([[1, 2], [3, 4, 5]], {}), ([[1, 2], [3, float("nan")]], {}),
    ([[1, 1], [2, 2]], {}), ([[1e308, -1e308], [1, 2]], {}),
    ([1, 2, 3, 4, 5], {"subgroup_size": 2}),
    ([1, 2, 3, 4], {"subgroup_size": True}),
    ([1, 2, 3, 4], {"subgroup_size": 1}),
    ([1, 2, 3, 4], {"subgroup_size": 2.0}),
    ([[1, 2], [3, 4]], {"subgroup_size": 2}),
])
def test_subgroup_charts_reject_invalid_subgroups(data, kwargs, chart):
    with pytest.raises(ValueError):
        chart(data, **kwargs)


def test_control_chart_scope_and_name_validation():
    with pytest.raises(ValueError, match="2 through 25"):
        xbar_r_chart([list(range(26)), list(range(26))])
    for chart in (i_mr_chart, xbar_r_chart, xbar_s_chart):
        with pytest.raises(ValueError, match="name"):
            chart([], name="bad\nname")


@pytest.mark.parametrize("size,d2,d3", [
    (2, 2 / np.sqrt(np.pi), np.sqrt(2 - 4 / np.pi)),
    (3, 1.693, 0.8884), (7, 2.704, 0.8332), (25, 3.931, 0.7084),
])
def test_xbar_r_pooled_sigma_uses_total_degrees_of_freedom_and_model_range_center(size, d2, d3):
    rows = np.array([np.arange(size) * scale + offset for scale, offset in [(1, 8), (2, 9), (3, 10)]])
    result = xbar_r_chart(rows, sigma_method="pooled")
    default = xbar_r_chart(rows)
    df = rows.shape[0] * (size - 1)
    correction = chi.mean(df) / np.sqrt(df)
    sigma = np.sqrt(np.mean(np.var(rows, axis=1, ddof=1))) / correction
    expected_mean = rows.mean()
    assert result.sigma_within == pytest.approx(sigma, rel=1e-12)
    assert result.location.points == pytest.approx(rows.mean(axis=1))
    assert result.variation.points == pytest.approx(np.ptp(rows, axis=1))
    assert result.location.center_line == pytest.approx(expected_mean)
    assert result.location.lower_control_limit == pytest.approx(expected_mean - 3 * sigma / np.sqrt(size))
    assert result.location.upper_control_limit == pytest.approx(expected_mean + 3 * sigma / np.sqrt(size))
    assert result.variation.center_line == pytest.approx(d2 * sigma)
    assert result.variation.center_line != pytest.approx(np.ptp(rows, axis=1).mean())
    assert result.variation.lower_control_limit == pytest.approx(max(0, (d2 - 3 * d3) * sigma))
    assert result.variation.upper_control_limit == pytest.approx((d2 + 3 * d3) * sigma)
    assert "pooled" in result.estimation_method and "c4" in str(result)
    assert default == result
    assert Analysis(rows.ravel()).xbar_r_chart(size) == result


def test_size_two_range_estimators_share_exact_normal_constants():
    data = [0, 2, 0, 2]
    individuals = i_mr_chart(data)
    subgroups = xbar_r_chart([[0, 2], [0, 2]], sigma_method="rbar")
    capability = Analysis(data).capability(lsl=-2, usl=4)
    expected_sigma = np.sqrt(np.pi)
    expected_upper = 2 + 3 * np.sqrt(2 * np.pi - 4)
    assert individuals.sigma_within == pytest.approx(expected_sigma, rel=1e-12)
    assert subgroups.sigma_within == pytest.approx(expected_sigma, rel=1e-12)
    assert capability.std_within == pytest.approx(expected_sigma, rel=1e-12)
    assert individuals.variation.upper_control_limit == pytest.approx(expected_upper, rel=1e-12)
    assert subgroups.variation.upper_control_limit == pytest.approx(expected_upper, rel=1e-12)


@pytest.mark.parametrize("sigma_method", ["rbar", "pooled"])
def test_xbar_r_sigma_method_wrapper_and_mathematical_center_labels(sigma_method):
    rows = np.array([[9, 10, 11], [10, 12, 14], [8, 11, 14]])
    result = xbar_r_chart(rows, name="Length", tests="all", sigma_method=sigma_method)
    assert Analysis(rows.ravel()).xbar_r_chart(
        3, name="Length", tests="all", sigma_method=sigma_method,
    ) == result
    figure = result.plot()
    try:
        for ax, panel, label in zip(
            figure.axes, (result.location, result.variation), (r"$\bar{\bar{X}}$", r"$\bar{R}$"),
        ):
            for line, expected in zip(ax.lines[1:], [
                panel.upper_control_limit, panel.center_line, panel.lower_control_limit,
            ]):
                assert line.get_ydata() == pytest.approx([expected, expected])
            assert any(text.get_text() == f"{label} = {panel.center_line:.5g}" for text in ax.texts)
        figure.canvas.draw()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("size", [2, 9, 30])
def test_xbar_s_pooled_sigma_uses_total_degrees_of_freedom_and_model_stdev_center(size):
    rows = np.array([np.arange(size) * scale + offset for scale, offset in [(1, 8), (2, 9), (3, 10)]])
    result = xbar_s_chart(rows, sigma_method="pooled")
    df = rows.shape[0] * (size - 1)
    sigma = np.sqrt(np.mean(np.var(rows, axis=1, ddof=1))) / (chi.mean(df) / np.sqrt(df))
    c4 = chi.mean(size - 1) / np.sqrt(size - 1)
    center, spread = c4 * sigma, np.sqrt(1 - c4**2) * sigma
    assert result.sigma_within == pytest.approx(sigma, rel=1e-12)
    assert result.location.points == pytest.approx(rows.mean(axis=1))
    assert result.variation.points == pytest.approx(rows.std(axis=1, ddof=1))
    assert result.location.center_line == pytest.approx(rows.mean())
    assert result.location.lower_control_limit == pytest.approx(rows.mean() - 3 * sigma / np.sqrt(size))
    assert result.location.upper_control_limit == pytest.approx(rows.mean() + 3 * sigma / np.sqrt(size))
    assert result.variation.center_line == pytest.approx(center)
    assert result.variation.center_line != pytest.approx(rows.std(axis=1, ddof=1).mean())
    assert result.variation.lower_control_limit == pytest.approx(max(0, center - 3 * spread))
    assert result.variation.upper_control_limit == pytest.approx(center + 3 * spread)
    assert "pooled" in result.estimation_method and "c4" in str(result)
    assert xbar_s_chart(rows) == result
    assert Analysis(rows.ravel()).xbar_s_chart(size) == result


@pytest.mark.parametrize("sigma_method", ["sbar", "pooled"])
def test_xbar_s_sigma_method_wrapper_and_mathematical_center_labels(sigma_method):
    rows = np.array([[9, 10, 11], [10, 12, 14], [8, 11, 14]])
    result = xbar_s_chart(rows, name="Length", tests="all", sigma_method=sigma_method)
    assert Analysis(rows.ravel()).xbar_s_chart(
        3, name="Length", tests="all", sigma_method=sigma_method,
    ) == result
    figure = result.plot()
    try:
        for ax, panel, label in zip(
            figure.axes, (result.location, result.variation), (r"$\bar{\bar{X}}$", r"$\bar{S}$"),
        ):
            assert any(text.get_text() == f"{label} = {panel.center_line:.5g}" for text in ax.texts)
        figure.canvas.draw()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("sigma_method", ["invalid", "rbar", True, None])
def test_xbar_s_rejects_unknown_sigma_methods(sigma_method):
    with pytest.raises(ValueError, match="sigma_method"):
        xbar_s_chart([[1, 2], [3, 4]], sigma_method=sigma_method)


def test_xbar_s_pooled_rejects_zero_within_group_variation():
    with pytest.raises(ValueError, match="sigma"):
        xbar_s_chart([[1, 1], [2, 2]], sigma_method="pooled")


@pytest.mark.parametrize("sigma_method", ["invalid", "sbar", True, None])
def test_xbar_r_rejects_unknown_sigma_methods(sigma_method):
    with pytest.raises(ValueError, match="sigma_method"):
        xbar_r_chart([[1, 2], [3, 4]], sigma_method=sigma_method)


def test_xbar_r_pooled_rejects_zero_within_group_variation_and_unsupported_size():
    with pytest.raises(ValueError, match="sigma"):
        xbar_r_chart([[1, 1], [2, 2]], sigma_method="pooled")
    with pytest.raises(ValueError, match="2 through 25"):
        xbar_r_chart([list(range(26)), list(range(26))], sigma_method="pooled")


@pytest.mark.parametrize("test,values,expected", [
    (2, [0.5] * 10, (9, 10)),
    (2, [0.5] * 4 + [0] + [0.5] * 4, ()),
    (3, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (6, 7)),
    (3, [0, 0.1, 0.2, 0.2, 0.4, 0.5], ()),
    (4, [0, 0.5] * 7, (14,)),
    (4, [0, 0.5] * 6 + [0, 0], ()),
    (5, [2.5, 0, 2.1, 0], (3,)),
    (5, [2.5, 0, -2.5], ()),
    (5, [2.5, 0, 2], ()),
    (6, [1.1, 1.2, 0, 1.3, 1.4, 0], (5,)),
    (6, [1.1, 1.2, 0, -1.3, -1.4], ()),
    (6, [1.1, 1.2, 0, 1.3, 1], ()),
    (7, [0.5, -0.5] * 8, (15, 16)),
    (7, [1, -1] * 8, (15, 16)),
    (7, [0.5] * 7 + [1.01] + [0.5] * 7, ()),
    (8, [1.1, -1.1] * 5, (8, 9, 10)),
    (8, [1.1] * 8, (8,)),
    (8, [1.1] * 7 + [1], ()),
])
@pytest.mark.parametrize("sign", [1, -1])
def test_special_cause_rules_patterns_boundaries_and_mirror_symmetry(test, values, expected, sign):
    panel = _panel("I", np.asarray(values) * sign, 1, 0.0, 1.0, tests=(test,))
    assert panel.out_of_control == expected
    assert panel.test_results[0].test == test
    assert panel.test_results[0].out_of_control == expected


@pytest.mark.parametrize("test,length", [(2, 8), (3, 5), (4, 13), (5, 2), (6, 4), (7, 14), (8, 7)])
def test_special_cause_rules_require_a_complete_window(test, length):
    assert not _panel("I", np.arange(length) + 2.5, 1, 0.0, 1.0, tests=(test,)).out_of_control


def test_special_cause_zone_tests_do_not_flag_a_new_point_in_the_inner_zone():
    five = _panel("I", np.array([0, 2.5, 2.6, 0]), 1, 0.0, 1.0, tests=(5,))
    six = _panel("I", np.array([1.1, 1.2, 1.3, 1.4, 0]), 1, 0.0, 1.0, tests=(6,))
    assert five.out_of_control == (3,)
    assert not six.out_of_control


@pytest.mark.parametrize("test,values", [
    (2, [0.5] * 10), (3, np.arange(7) / 10), (4, [0, 0.5] * 8),
])
def test_dispersion_rule_signals_preserve_original_observation_indices(test, values):
    panel = _panel("MR", np.array(values), 2, 0.25, 1.0, nonnegative=True, tests=(test,))
    width = {2: 9, 3: 6, 4: 14}[test]
    assert panel.out_of_control == tuple(range(width + 1, len(values) + 2))


@pytest.mark.parametrize("chart", [i_mr_chart, xbar_r_chart, xbar_s_chart])
def test_variable_charts_enable_all_applicable_tests_without_changing_estimated_limits(chart):
    data = [10, 11] * 20 + [25, 26] if chart is i_mr_chart else [[9, 10, 11]] * 30 + [[19, 20, 21]]
    default = chart(data)
    result = chart(data, tests="all")
    assert result.tests == tuple(range(1, 9))
    for new, old, available in (
        (result.location, default.location, range(1, 9)),
        (result.variation, default.variation, range(1, 5)),
    ):
        assert [test.test for test in new.test_results] == list(available)
        assert [test.test for test in old.test_results] == [1]
        assert new.test_results[0] == old.test_results[0]
        assert new.lower_control_limit == old.lower_control_limit
        assert new.center_line == old.center_line
        assert new.upper_control_limit == old.upper_control_limit
        assert new.points == old.points
    assert "false alarms" in str(result)
    flat = np.asarray(data).ravel()
    args = () if chart is i_mr_chart else (3,)
    assert getattr(Analysis(flat), chart.__name__)(*args, tests="all") == result


def test_control_chart_test_selection_is_normalized_and_unevaluated_dispersion_is_explicit():
    values = [10, 11] * 20 + [25, 26]
    selected = i_mr_chart(values, tests=iter([6, 1, 6]))
    assert selected.tests == (1, 6)
    assert [test.test for test in selected.location.test_results] == [1, 6]
    assert [test.test for test in selected.variation.test_results] == [1]
    zone_only = i_mr_chart(values, tests=(5,))
    assert not zone_only.variation.test_results
    assert "MR: not evaluated" in str(zone_only)
    assert "process variation was not assessed" in str(zone_only)


@pytest.mark.parametrize("tests", ["ALL", "1", [], [0], [9], [True], [np.bool_(True)], [1.0], 1, None])
def test_invalid_control_chart_test_selection_is_rejected(tests):
    with pytest.raises(ValueError, match="tests"):
        i_mr_chart([10, 11, 12], tests=tests)


def test_multiple_failed_rules_remain_in_report_but_plot_uses_lowest_test_number():
    result = i_mr_chart([10, 11] * 20 + [25, 26], tests="all")
    tests = {test.test: test.out_of_control for test in result.location.test_results}
    assert 42 in tests[1] and 42 in tests[5]
    assert tests[2]
    assert "Test 5:" in str(result) and "Failed at points: 42" in str(result)
    figure = result.plot()
    try:
        for ax, panel in zip(figure.axes, (result.location, result.variation)):
            labels = {int(text.xy[0]): text.get_text() for text in ax.texts if isinstance(text, Annotation)}
            assert tuple(labels) == panel.out_of_control
            for index, label in labels.items():
                assert label == str(min(t.test for t in panel.test_results if index in t.out_of_control))
            if panel is result.location:
                assert labels[42] == "1"
                assert "2" in labels.values()
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_p_chart_uses_pooled_proportion_and_size_specific_limits():
    result = p_chart([10, 20, 50], [100, 200, 100], name="Rejected")
    assert isinstance(result, AttributeControlChartResult)
    assert result.estimate == pytest.approx(0.2)
    assert result.points == pytest.approx([0.1, 0.1, 0.5])
    assert result.center_lines == pytest.approx([0.2] * 3)
    assert result.lower_control_limits == pytest.approx([0.08, 0.1151471863, 0.08])
    assert result.upper_control_limits == pytest.approx([0.32, 0.2848528137, 0.32])
    assert result.out_of_control == (2, 3)
    assert result.counts == (10, 20, 50)
    assert result.subgroup_sizes == (100, 200, 100)
    assert "Special-cause signals were detected" in str(result)


def test_np_chart_allows_varying_centers_and_limits_like_minitab():
    result = np_chart([10, 20, 50], [100, 200, 100])
    assert result.estimate == pytest.approx(0.2)
    assert result.points == (10, 20, 50)
    assert result.center_lines == (20, 40, 20)
    assert result.lower_control_limits == pytest.approx([8, 23.0294372515, 8])
    assert result.upper_control_limits == pytest.approx([32, 56.9705627485, 32])
    assert result.out_of_control == (2, 3)


def test_c_chart_limits_and_signal_indices():
    result = c_chart([1] * 19 + [21])
    assert result.estimate == 2
    assert result.points == (1,) * 19 + (21,)
    assert result.center_lines == (2,) * 20
    assert result.lower_control_limits == (0,) * 20
    assert result.upper_control_limits == pytest.approx([6.2426406871] * 20)
    assert result.out_of_control == (20,)
    assert "same inspection exposure" in str(result)


def test_c_chart_can_have_a_positive_lower_limit():
    result = c_chart([16, 16])
    assert result.lower_control_limits == (4, 4)
    assert result.upper_control_limits == (28, 28)
    assert not result.out_of_control


def test_u_chart_uses_total_defects_over_total_exposure():
    result = u_chart([10, 20, 50], [1, 2, 1])
    assert result.estimate == 20
    assert result.points == (10, 10, 50)
    assert result.center_lines == (20, 20, 20)
    assert result.lower_control_limits == pytest.approx([6.5835921350, 10.5131670195, 6.5835921350])
    assert result.upper_control_limits == pytest.approx([33.4164078650, 29.4868329805, 33.4164078650])
    assert result.out_of_control == (2, 3)


def test_u_chart_accepts_fractional_inspection_units_not_fractional_defects():
    result = u_chart([2, 6, 4], [0.5, 1.5, 1])
    assert result.estimate == 4
    assert result.points == (4, 4, 4)
    assert result.lower_control_limits == (0, 0, 0)
    assert result.upper_control_limits == pytest.approx([12.4852813742, 8.8989794856, 10])
    assert not result.out_of_control
    assert "does not prove" in str(result)
    assert u_chart([1, 1], 1e-200).upper_control_limits == pytest.approx([4e200, 4e200])


@pytest.mark.parametrize("chart,upper", [(p_chart, 1), (np_chart, 2)])
def test_binomial_control_limits_are_clipped_to_possible_counts(chart, upper):
    result = chart([1, 1], 2)
    assert result.lower_control_limits == (0, 0)
    assert result.upper_control_limits == (upper, upper)
    assert not result.out_of_control


def test_attribute_test_one_does_not_flag_points_on_control_limits():
    result = c_chart([4, 28] + [16] * 24)
    assert result.estimate == 16
    assert result.lower_control_limits == (4,) * 26
    assert result.upper_control_limits == (28,) * 26
    assert not result.out_of_control
    assert not result.warnings


@pytest.mark.parametrize("chart", [p_chart, np_chart, c_chart, u_chart])
def test_attribute_zero_baseline_has_visible_degenerate_and_small_count_warnings(chart):
    result = chart([0, 0]) if chart is c_chart else chart([0, 0], 10)
    assert result.lower_control_limits == (0, 0)
    assert result.upper_control_limits == (0, 0)
    assert "model variance is zero" in str(result)
    assert "below 5" in str(result)
    assert "preliminary" in str(result)
    figure = result.plot()
    try:
        assert any("collapsed" in text.get_text() for text in figure.texts)
        figure.canvas.draw()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("chart", [p_chart, np_chart])
def test_all_defective_baseline_is_accepted_with_warning(chart):
    result = chart([10, 20], [10, 20])
    assert result.estimate == 1
    assert result.upper_control_limits == result.lower_control_limits == result.points
    assert any("model variance is zero" in warning for warning in result.warnings)


@pytest.mark.parametrize("chart", [p_chart, np_chart, c_chart, u_chart])
def test_attribute_analysis_wrappers_and_scalar_sizes(chart):
    values = np.array([3, 7, 12], dtype=np.int64)
    args = () if chart is c_chart else (20,)
    result = chart(iter(values), *args, name="Inspections")
    assert getattr(Analysis(values), chart.__name__)(*args) == chart(values, *args)
    assert getattr(Analysis(values), chart.__name__)(*args, name="Inspections") == result
    if chart is not c_chart:
        assert chart(values, iter([20, 20, 20]), name="Inspections") == result
    with pytest.raises(ValueError, match="name"):
        chart(values, *args, name="\n")


@pytest.mark.parametrize("chart", [p_chart, np_chart, c_chart, u_chart])
def test_attribute_plot_shows_points_limits_and_test_one_markers(chart):
    result = c_chart([1] * 19 + [21]) if chart is c_chart else chart([10, 20, 50], [100, 200, 100])
    figure = result.plot()
    try:
        assert len(figure.axes) == 1
        ax = figure.axes[0]
        assert ax.lines[0].get_ydata() == pytest.approx(result.points)
        assert ax.lines[0].get_xdata() == pytest.approx(range(1, len(result.points) + 1))
        for line, limits in zip(ax.lines[1:], [
            result.upper_control_limits, result.center_lines, result.lower_control_limits,
        ]):
            expected = limits if len(set(limits)) > 1 else limits[:1] * 2
            assert line.get_ydata() == pytest.approx(expected)
        if result.out_of_control:
            assert np.asarray(ax.collections[0].get_offsets())[:, 0] == pytest.approx(result.out_of_control)
        if chart is np_chart:
            assert any("CL (last)" in text.get_text() for text in ax.texts)
        assert ax.get_xlabel() == "Subgroup"
        figure.canvas.draw()
    finally:
        plt.close(figure)


@pytest.mark.parametrize("data", [
    [], [1], [-1, 2], [1.5, 2], [float("nan"), 2], [float("inf"), 2],
    [True, 2], [np.bool_(True), 2], ["1", "2"], [[1, 2], [3, 4]],
    [2**53 + 1, 0], [2**53, 1],
])
def test_attribute_counts_reject_invalid_values(data):
    with pytest.raises(ValueError):
        c_chart(data)


@pytest.mark.parametrize("sizes", [
    0, -2, 1.5, True, np.bool_(True), float("nan"), float("inf"),
    [10], [10, 0], [10, 1.5], [10, float("nan")], ["10", "20"], [[10], [20]],
    [2**53, 1],
])
def test_binomial_subgroup_sizes_must_be_positive_integers_with_matching_length(sizes):
    with pytest.raises(ValueError):
        p_chart([1, 2], sizes)


@pytest.mark.parametrize("chart", [p_chart, np_chart])
def test_binomial_counts_cannot_exceed_subgroup_size(chart):
    with pytest.raises(ValueError, match="cannot exceed"):
        chart([1, 11], [10, 10])


@pytest.mark.parametrize("sizes", [0, -1, True, [1, 0], [1], [1, float("inf")]])
def test_u_chart_requires_positive_finite_exposures(sizes):
    with pytest.raises(ValueError):
        u_chart([1, 2], sizes)


def test_u_chart_rejects_nonrepresentable_rates():
    with pytest.raises(ValueError, match="finite"):
        u_chart([1, 1], 1e-310)
