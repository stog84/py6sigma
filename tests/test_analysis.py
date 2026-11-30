import math
import re
import warnings
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.sandbox.stats.runs import runstest_1samp

from py6sigma import (
    Analysis, ChiSquareResult, CorrelationResult, EqualVariancesResult, LinearRegressionResult, MannWhitneyResult, MoodMedianResult, OneProportionResult, OneSampleSignResult, OneVarianceResult, OneWayAnovaResult, PairedTResult, TwoVarianceResult,
    TwoProportionResult, chi_square_test, one_proportion_test, two_proportion_test, pareto_chart, scatter_plot, sigma_level,
)
from py6sigma._equal_variances import _normal_range_sf


DATA = [12, 13, 11, 15, 18, 14, 16, 11, 13, 17]

HOSPITAL_A = [81, 77, 75, 74, 86, 90, 62, 73, 91, 98, 81, 85, 77, 78, 83, 90, 78, 76, 71, 80]
HOSPITAL_B = [89, 64, 35, 68, 69, 55, 37, 57, 42, 49, 59, 58, 65, 71, 67, 58, 63, 68, 55, 57]


def test_two_proportion_matches_minitab_summer_jobs_example():
    result = two_proportion_test(725, 802, 573, 712)
    assert isinstance(result, TwoProportionResult)
    assert result.proportion1 == pytest.approx(0.90399002494)
    assert result.proportion2 == pytest.approx(0.80477528090)
    assert result.difference == pytest.approx(0.09921474404)
    assert result.statistic == pytest.approx(5.4708630388)
    assert result.p_value == pytest.approx(4.478493042e-8)
    assert result.fisher_p_value == pytest.approx(4.029421599e-8)
    assert result.confidence_interval == pytest.approx((0.063671, 0.134759), abs=5e-7)
    assert "Null hypothesis         p1 - p2 = 0" in str(result)
    assert "Alternative hypothesis  p1 - p2 not = 0" in str(result)
    assert "Conclusions (with 95% confidence):" in str(result)
    assert str(result).count("There is sufficient evidence") == 2
    assert not result.warnings


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_two_proportion_nonzero_null_and_one_sided_bounds(alternative):
    result = two_proportion_test(
        40, 100, 30, 120, hypothesized_difference=0.05, alternative=alternative,
        confidence_level=0.9,
    )
    se = math.sqrt(0.4 * 0.6 / 100 + 0.25 * 0.75 / 120)
    z = (0.4 - 0.25 - 0.05) / se
    expected_p = (2 * stats.norm.sf(abs(z)) if alternative == "two-sided"
                  else stats.norm.cdf(z) if alternative == "less" else stats.norm.sf(z))
    assert result.statistic == pytest.approx(z)
    assert result.p_value == pytest.approx(expected_p)
    critical = stats.norm.isf(0.05 if alternative == "two-sided" else 0.1)
    expected = (
        0.15 - critical * se if alternative != "less" else -math.inf,
        0.15 + critical * se if alternative != "greater" else math.inf,
    )
    assert result.confidence_interval == pytest.approx(expected)
    assert result.fisher_p_value is None
    report = str(result)
    assert "not applicable to a nonzero hypothesized difference" in report
    assert "Conclusions (with 90% confidence):" in report
    assert ("CI for Difference" if alternative == "two-sided" else
            "Upper Bound" if alternative == "less" else "Lower Bound") in report


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_two_proportion_pooled_z_and_fisher_match_scipy(alternative):
    counts = [[12, 38], [28, 42]]
    result = two_proportion_test(12, 50, 28, 70, pooled=True, alternative=alternative)
    chi_square = stats.chi2_contingency(counts, correction=False)
    assert result.statistic == pytest.approx(-math.sqrt(chi_square.statistic))
    expected_p = (chi_square.pvalue if alternative == "two-sided" else
                  stats.norm.cdf(result.statistic) if alternative == "less"
                  else stats.norm.sf(result.statistic))
    assert result.p_value == pytest.approx(expected_p)
    assert result.fisher_p_value == pytest.approx(stats.fisher_exact(counts, alternative=alternative).pvalue)
    assert result.confidence_interval == two_proportion_test(12, 50, 28, 70, alternative=alternative).confidence_interval
    assert result.test_standard_error != result.standard_error


@pytest.mark.parametrize("alternative,reverse", [("two-sided", "two-sided"), ("less", "greater")])
def test_two_proportion_swapping_samples_reverses_difference(alternative, reverse):
    original = two_proportion_test(19, 40, 27, 70, alternative=alternative)
    swapped = two_proportion_test(27, 70, 19, 40, alternative=reverse)
    assert swapped.difference == pytest.approx(-original.difference)
    assert swapped.statistic == pytest.approx(-original.statistic)
    assert swapped.p_value == pytest.approx(original.p_value)
    assert swapped.fisher_p_value == pytest.approx(original.fisher_p_value)
    assert original.confidence_interval is not None and swapped.confidence_interval is not None
    assert swapped.confidence_interval == pytest.approx(
        (-original.confidence_interval[1], -original.confidence_interval[0])
    )


def test_two_proportion_small_samples_keep_method_conclusions_separate():
    result = two_proportion_test(1, 10, 5, 10, name1="Before", name2="After")
    assert result.p_value < 0.05 < result.fisher_p_value
    report = str(result)
    assert "fewer than 5 events or non-events" in report
    assert "Normal approximation: There is sufficient evidence" in report
    assert "Fisher's exact: There is insufficient evidence" in report
    assert "for Before differs from that for After" in report


def test_two_proportion_zero_standard_errors_explicitly_unavailable():
    result = two_proportion_test(0, 10, 0, 10)
    assert result.statistic is None and result.p_value is None
    assert result.confidence_interval is None
    assert result.fisher_p_value == 1
    assert "normal Z-test is unavailable" in str(result)
    assert "Normal approximation: Conclusion unavailable" in str(result)

    pure = two_proportion_test(10, 10, 0, 10, pooled=True)
    assert pure.confidence_interval is None
    assert pure.statistic == pytest.approx(math.sqrt(20))
    assert pure.fisher_p_value == pytest.approx(1.082508822e-5)
    assert "Confidence bounds are unavailable" in str(pure)


def test_two_proportion_raw_binary_samples_and_event_selection():
    first, second = [1, 0, 0, 1, 1], [1, 0, 0, 0, 0, 1]
    for event, counts in [(1, (3, 2)), (0, (2, 4))]:
        result = Analysis(first).two_proportion_test(second, event=event, name1="A", name2="B")
        expected = two_proportion_test(counts[0], 5, counts[1], 6, name1="A", name2="B")
        assert result == expected
    for first, second in [([0, 2], [0, 1]), ([0, 1], [1, 3])]:
        with pytest.raises(ValueError, match="only 0 and 1"):
            Analysis(first).two_proportion_test(second)
    with pytest.raises(ValueError, match="event must"):
        Analysis([0, 1]).two_proportion_test([0, 1], event=True)


@pytest.mark.parametrize("counts,kwargs", [
    ((-1, 10, 1, 10), {}), ((11, 10, 1, 10), {}), ((1, 10, 11, 10), {}),
    ((1, 0, 1, 10), {}), ((1.0, 10, 1, 10), {}), ((1, 10, True, 10), {}),
    ((1, 2**53, 1, 10), {}),
    ((1, 10, 2, 10), {"hypothesized_difference": float("nan")}),
    ((1, 10, 2, 10), {"hypothesized_difference": 1.1}),
    ((1, 10, 2, 10), {"hypothesized_difference": True}),
    ((1, 10, 2, 10), {"hypothesized_difference": 0.1, "pooled": True}),
    ((1, 10, 2, 10), {"pooled": 1}),
    ((1, 10, 2, 10), {"alternative": "invalid"}),
    ((1, 10, 2, 10), {"confidence_level": 0}),
    ((1, 10, 2, 10), {"confidence_level": 1}),
    ((1, 10, 2, 10), {"confidence_level": True}),
    ((1, 10, 2, 10), {"confidence_level": 1e-20}),
    ((1, 10, 2, 10), {"name1": ""}),
    ((1, 10, 2, 10), {"name2": "A\nB"}),
    ((1, 10, 2, 10), {"name1": "Same", "name2": "Same"}),
])
def test_two_proportion_rejects_invalid_input(counts, kwargs):
    with pytest.raises(ValueError):
        two_proportion_test(*counts, **kwargs)


def test_one_proportion_matches_minitab_adjusted_blaker_example():
    result = one_proportion_test(87, 1000, 0.065, name="Purchase")
    assert isinstance(result, OneProportionResult)
    assert result.sample_proportion == pytest.approx(0.087)
    assert result.confidence_interval == pytest.approx((0.070617, 0.106130), abs=5e-7)
    assert result.p_value == pytest.approx(0.00691063445)
    assert "Adjusted Blaker exact method" in str(result)
    assert "P-Value = 0.007" in str(result)
    assert "Conclusion (with 95% confidence): There is sufficient evidence" in str(result)


@pytest.mark.parametrize("events,trials,expected", [
    (3, 10, (0.08726443, 0.61941066)),
    (29, 99, (0.2097022, 0.3929079)),
    (59, 355, (0.1300807, 0.2090809)),
])
def test_one_proportion_blaker_confidence_interval_published_cases(events, trials, expected):
    result = one_proportion_test(events, trials)
    assert result.confidence_interval == pytest.approx(expected, abs=1e-7)
    assert result.p_value is None
    assert "Conclusion" not in str(result)


@pytest.mark.parametrize("alternative", ["less", "greater"])
def test_one_proportion_one_sided_exact_matches_scipy(alternative):
    result = one_proportion_test(129, 421, 0.56, alternative=alternative)
    reference = stats.binomtest(129, 421, 0.56, alternative=alternative)
    interval = reference.proportion_ci(confidence_level=0.95, method="exact")
    assert result.p_value == pytest.approx(reference.pvalue)
    assert result.confidence_interval == pytest.approx((interval.low, interval.high))
    assert "Clopper-Pearson exact method" in str(result)
    if alternative == "greater":
        assert result.sample_proportion == pytest.approx(0.30641330166270786)
        assert result.confidence_interval[0] == pytest.approx(0.2693679043971188)
        assert "insufficient evidence" in str(result)


def test_one_proportion_raw_binary_and_event_selection():
    data = Analysis([0, 1, 0, 0, 1])
    for event, count in [(0, 3), (1, 2)]:
        result = data.one_proportion_test(0.5, event=event)
        expected = one_proportion_test(count, 5, 0.5)
        assert result.events == count
        assert result.p_value == pytest.approx(expected.p_value)
        assert result.confidence_interval == pytest.approx(expected.confidence_interval)
        assert f"event = {event}" in str(result)
    assert Analysis([1, 1]).one_proportion_test().events == 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        Analysis([0, 2]).one_proportion_test()
    with pytest.raises(ValueError, match="event must"):
        data.one_proportion_test(event=True)


def test_one_proportion_zero_all_events_and_null_boundary():
    zero = one_proportion_test(0, 10, 0)
    all_events = one_proportion_test(10, 10, 1)
    assert zero.p_value == all_events.p_value == 1
    assert zero.confidence_interval == pytest.approx((0, 0.2829347077856368))
    assert all_events.confidence_interval == pytest.approx((0.7170652922143632, 1))
    assert one_proportion_test(0, 10, 1).p_value == 0
    assert one_proportion_test(10, 10, 0).p_value == 0


def test_one_proportion_adjusted_p_value_matches_interval_decisions():
    for events in [1, 3, 7, 9]:
        interval = one_proportion_test(events, 10).confidence_interval
        for proportion in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
            result = one_proportion_test(events, 10, proportion)
            assert result.p_value is not None
            assert (result.p_value > 0.05) == (interval[0] < proportion < interval[1])


def test_one_proportion_adjusts_blaker_p_value_at_discontinuity():
    result = one_proportion_test(23, 24, 0.88, confidence_level=0.648)
    unadjusted = stats.binom.sf(22, 24, 0.88) + stats.binom.cdf(19, 24, 0.88)
    assert result.p_value is not None
    assert unadjusted < 0.352 < result.p_value
    assert result.confidence_interval[0] < 0.88 < result.confidence_interval[1]
    assert "insufficient evidence" in str(result)


@pytest.mark.parametrize("events,trials,kwargs", [
    (-1, 10, {}), (11, 10, {}), (0, 0, {}), (1.0, 10, {}),
    (True, 10, {}), (1, True, {}), (1, 2**53 + 1, {}),
    (1, 2, {"hypothesized_proportion": -0.1}),
    (1, 2, {"hypothesized_proportion": float("nan")}),
    (1, 2, {"hypothesized_proportion": True}),
    (1, 2, {"alternative": "invalid"}), (1, 2, {"confidence_level": 1}),
    (1, 2, {"confidence_level": 1e-20}), (1, 2, {"name": ""}),
])
def test_one_proportion_rejects_invalid_input(events, trials, kwargs):
    with pytest.raises(ValueError):
        one_proportion_test(events, trials, **kwargs)


def test_chi_square_association_matches_minitab_umbrella_example():
    result = chi_square_test(
        [[48, 47, 48], [76, 47, 32], [36, 40, 34]],
        row_labels=["East", "Central", "West"], column_labels=["Sun", "Rain", "Cloud"],
        row_name="Location", column_name="Weather",
    )
    assert isinstance(result, ChiSquareResult)
    assert result.total == 408
    assert result.row_totals == (143, 155, 110)
    assert result.column_totals == (160, 134, 114)
    assert result.degrees_of_freedom == 4
    assert result.expected[0][0] == pytest.approx(56.0784313725)
    assert sum(map(sum, result.contributions)) == pytest.approx(11.7876546766)
    assert result.methods[0].statistic == pytest.approx(11.7876546766)
    assert result.methods[0].p_value == pytest.approx(0.0190021924)
    assert result.methods[1].statistic == pytest.approx(11.8161941349)
    assert result.methods[1].p_value == pytest.approx(0.0187717377)
    report = str(result)
    assert "Location and Weather are independent" in report
    assert "Conclusions (with 95% confidence):" in report
    assert report.count("sufficient evidence to conclude") == 2
    assert "Warning:" not in report


def test_chi_square_example_33_and_expected_count_warning():
    result = chi_square_test(
        [[3, 20, 4], [3, 22, 12]],
        row_labels=["Males", "Females"], column_labels=["Slight", "Moderate", "A Lot"],
        row_name="Group", column_name="Response category",
    )
    np.testing.assert_allclose(
        result.expected, [[2.53125, 17.71875, 6.75], [3.46875, 24.28125, 9.25]]
    )
    assert result.methods[0].statistic == pytest.approx(2.596119929)
    assert result.methods[0].p_value == pytest.approx(0.2730610275)
    assert result.methods[1].statistic == pytest.approx(2.712338530)
    assert result.methods[1].p_value == pytest.approx(0.2576458620)
    report = str(result)
    assert "2 of 6 expected counts (33.3%) are below 5" in report
    assert report.count("insufficient evidence") == 2
    assert "association alone does not establish causation" in report


def test_chi_square_no_yates_with_zero_observed_and_small_expected_counts():
    result = chi_square_test([[0, 10], [5, 10]])
    assert result.methods[0].statistic == pytest.approx(4.1666666667)
    assert result.methods[1].statistic == pytest.approx(5.9246961281)
    assert result.methods[0].p_value == pytest.approx(0.0412268333)
    assert result.methods[1].p_value == pytest.approx(0.0149301128)
    assert result.expected_below_five == 2
    assert "chi-square approximation may be unreliable" in str(result)

    suppressed = chi_square_test([[100, 0], [0, 1]])
    assert all(method.p_value is None for method in suppressed.methods)
    assert "P-values are unavailable because an expected count is below 1." in str(suppressed)
    assert str(suppressed).count("Conclusion unavailable") == 2
    assert chi_square_test([[1, 1], [1, 1]]).methods[0].p_value == pytest.approx(1)


def test_chi_square_likelihood_ratio_is_stable_for_large_nearly_independent_counts():
    result = chi_square_test([
        [500_000_000_000_000, 1_000_000_000_000_000],
        [1_000_000_000_000_000, 2_000_000_000_000_001],
    ])
    assert result.methods[1].statistic < 1e-12
    assert result.methods[1].p_value > 0.999


def test_chi_square_conclusions_use_each_p_value_and_inclusive_boundary():
    result = chi_square_test([[20, 10], [10, 20]], confidence_level=0.9)
    alpha = 1 - result.confidence_level
    result = replace(result, methods=(
        replace(result.methods[0], p_value=alpha),
        replace(result.methods[1], p_value=alpha + 0.001),
    ))
    report = str(result)
    assert "Pearson: There is sufficient evidence" in report
    assert "Likelihood Ratio: There is insufficient evidence" in report
    assert "Conclusions (with 90% confidence):" in report


@pytest.mark.parametrize("observed", [
    [], [[1, 2]], [[1], [2]], [[1, 2], [3]],
    [[0, 0], [1, 2]], [[1, 0], [2, 0]],
    [[1, -1], [1, 2]], [[1, 1.5], [1, 2]], [[1, float("nan")], [1, 2]],
    [[1, float("inf")], [1, 2]], [[True, 1], [1, 2]], [[1, None], [1, 2]],
    [[2**53, 1], [1, 1]],
])
def test_chi_square_invalid_tables_rejected(observed):
    with pytest.raises(ValueError):
        chi_square_test(observed)


@pytest.mark.parametrize("kwargs", [
    {"row_labels": ["a"]}, {"column_labels": ["same", "same"]},
    {"row_labels": "ab"}, {"row_labels": ["a", ""]},
    {"row_name": ""}, {"column_name": "a\nb"}, {"confidence_level": 1},
    {"confidence_level": float("nan")}, {"confidence_level": True},
])
def test_chi_square_invalid_labels_and_confidence_rejected(kwargs):
    with pytest.raises(ValueError):
        chi_square_test([[1, 2], [3, 4]], **kwargs)


def test_linear_regression_matches_scipy_and_leave_one_out_fits():
    x = np.array([1., 2., 4., 5., 7., 8., 10., 11.])
    y = np.array([4., 5., 5.5, 9., 8., 11., 11., 13.])
    result = Analysis(y).linear_regression(x, response_name="Output", predictor_name="Input", confidence_level=0.9)
    expected = stats.linregress(x, y)
    assert isinstance(result, LinearRegressionResult)
    intercept, slope = result.coefficients
    assert slope.estimate == pytest.approx(expected.slope)
    assert intercept.estimate == pytest.approx(expected.intercept)
    assert slope.standard_error == pytest.approx(expected.stderr)
    assert intercept.standard_error == pytest.approx(expected.intercept_stderr)
    assert slope.p_value == pytest.approx(expected.pvalue)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.f_value == pytest.approx((expected.slope / expected.stderr)**2)
    assert result.r_squared == pytest.approx(expected.rvalue**2)
    assert result.adjusted_r_squared == pytest.approx(1 - (1 - expected.rvalue**2) * (len(x) - 1) / (len(x) - 2))
    critical = stats.t.ppf(.95, len(x) - 2)
    assert slope.confidence_interval == pytest.approx(
        (expected.slope - critical * expected.stderr, expected.slope + critical * expected.stderr)
    )
    expected_fits = expected.intercept + expected.slope * x
    assert result.fitted_values == pytest.approx(expected_fits)
    assert result.residuals == pytest.approx(y - expected_fits)
    loo_errors = []
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        fit = stats.linregress(x[mask], y[mask])
        loo_errors.append(y[i] - (fit.intercept + fit.slope * x[i]))
    assert result.predicted_r_squared == pytest.approx(1 - sum(np.square(loo_errors)) / sum((y - y.mean())**2))
    report = str(result)
    assert "Null hypothesis" in report and "Alternative hypothesis" in report
    assert "Conclusion (with 90% confidence): Input has a statistically significant linear association with Output." in report
    assert (f"Model fit: The model explains {result.r_squared * 100:.2f}% of the observed variation "
            f"in Output (adjusted R-Sq = {result.adjusted_r_squared * 100:.2f}%).") in report
    assert "regression alone does not establish causation" in report


def test_linear_regression_lack_of_fit_and_residual_plots():
    x = [0, 0, 1, 1, 2, 2]
    y = [0.8, 1.3, 1.9, 2.4, 3.8, 4.2]
    result = Analysis(y).linear_regression(x)
    lof = result.lack_of_fit
    assert lof is not None
    assert (lof.df, lof.pure_error_df) == (1, 3)
    assert lof.ss == pytest.approx(0.1875)
    assert lof.pure_error_ss == pytest.approx(0.33)
    assert lof.f_value == pytest.approx((0.1875 / 1) / (0.33 / 3))
    assert lof.p_value == pytest.approx(stats.f.sf(lof.f_value, 1, 3))
    assert "Lack-of-Fit" in str(result) and "Pure Error" in str(result)
    fig = result.residual_plots()
    try:
        assert [ax.get_title() for ax in fig.axes] == [
            "Normal Probability Plot", "Versus Fits", "Histogram", "Versus Order",
        ]
        assert np.asarray(fig.axes[1].collections[0].get_offsets()[:, 0]) == pytest.approx(result.fitted_values)
        assert fig.axes[3].lines[0].get_ydata() == pytest.approx(result.residuals)
    finally:
        plt.close(fig)


def test_linear_regression_handles_unavailable_inference_and_predicted_r_squared():
    perfect = Analysis([3, 5, 7, 9, 11, 13]).linear_regression([1, 2, 3, 4, 5, 6])
    assert perfect.p_value is None
    assert all(c.p_value is None and c.confidence_interval is None for c in perfect.coefficients)
    assert "Conclusion unavailable" in str(perfect)
    high_leverage = Analysis([1, 2, 3]).linear_regression([0, 0, 1])
    assert high_leverage.predicted_r_squared is None
    assert "Predicted R-Sq unavailable" in str(high_leverage)
    poor_fit = Analysis([4, 2, 5, 3]).linear_regression([1, 2, 3, 4])
    assert poor_fit.predicted_r_squared < 0
    assert "R-Sq(pred) = 0.00%" in str(poor_fit)
    assert "calculated value is negative" in str(poor_fit)
    assert "insufficient evidence" in str(poor_fit)
    assert "Model fit: The model explains 0.00% of the observed variation in Data (adjusted R-Sq = -50.00%)." in str(poor_fit)


def test_linear_regression_large_predictor_offset_preserves_standard_error():
    x = np.array([1e16 + offset for offset in (0, 2, 4, 6, 8, 10, 12, 14)])
    y = [1, 4, 5, 9, 10, 12, 16, 19]
    result = Analysis(y).linear_regression(x)
    expected = stats.linregress(x - x[0], y)
    assert result.coefficients[1].estimate == pytest.approx(expected.slope)
    assert result.coefficients[1].standard_error == pytest.approx(expected.stderr)
    assert result.coefficients[1].p_value == pytest.approx(result.p_value)


def test_linear_regression_fitted_line_plot_uses_original_observations_and_fit():
    x = [4, 1, 3, 2]
    y = [2, 8, 3, 5]
    result = Analysis(y).linear_regression(x, response_name="Loss", predictor_name="Time")
    x[0], y[0] = 100, 100
    fig, ax = plt.subplots()
    try:
        assert result.fitted_line_plot(ax) is ax
        points = np.asarray(ax.collections[0].get_offsets())
        np.testing.assert_allclose(points, [[4, 2], [1, 8], [3, 3], [2, 5]])
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [1, 4])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [result.fitted_values[1], result.fitted_values[0]])
        assert ax.get_xlabel() == "Time" and ax.get_ylabel() == "Loss"
        assert "Fitted Line Plot\nLoss = " in ax.get_title()
        assert " - " in ax.get_title()
        assert f"R-Sq(adj)  {result.adjusted_r_squared * 100:.1f}%" in ax.texts[0].get_text()
    finally:
        plt.close(fig)
    with pytest.raises(ValueError, match="observations are unavailable"):
        replace(result, predictor_values=()).fitted_line_plot()


def test_fitted_line_plot_preserves_numerically_stable_fitted_values():
    x = np.array([1e16 + offset for offset in (0, 2, 4, 6, 8, 10, 12, 14)])
    result = Analysis([1, 4, 5, 9, 10, 12, 16, 19]).linear_regression(x)
    ax = result.fitted_line_plot()
    try:
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [result.fitted_values[0], result.fitted_values[-1]])
        ax.figure.canvas.draw()
        box = ax.texts[0].get_bbox_patch().get_window_extent(ax.figure.canvas.get_renderer())
        assert box.x1 < ax.figure.bbox.x1
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("degree", [2, 3])
def test_polynomial_regression_matches_independent_least_squares(degree):
    x = np.array([-3., -2., -1., 0., 1., 2., 3., 4.])
    y = 4 + 0.8*x - 0.4*x**2 + 0.1*x**3 + np.array([0.3, -0.5, 0.6, -0.2, 0.1, -0.3, 0.4, -0.4])
    result = Analysis(y).linear_regression(
        x, degree=degree, response_name="Output", predictor_name="Input", confidence_level=0.9,
    )
    design = np.vander(x, degree + 1, increasing=True)
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = design @ coefficients
    residuals = y - fitted
    df = len(x) - degree - 1
    mse = np.sum(residuals**2) / df
    standard_errors = np.sqrt(np.diag(np.linalg.inv(design.T @ design)) * mse)
    expected_t = coefficients / standard_errors
    expected_p = 2 * stats.t.sf(abs(expected_t), df)
    ss_total = np.sum((y - np.mean(y))**2)
    expected_f = (np.sum((fitted - np.mean(y))**2) / degree) / mse
    np.testing.assert_allclose([c.estimate for c in result.coefficients], coefficients, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose([c.standard_error for c in result.coefficients], standard_errors, rtol=1e-11)
    np.testing.assert_allclose([c.p_value for c in result.coefficients], expected_p, rtol=1e-11)
    np.testing.assert_allclose(result.fitted_values, fitted, atol=1e-12)
    assert result.f_value == pytest.approx(expected_f)
    assert result.p_value == pytest.approx(stats.f.sf(expected_f, degree, df))
    assert result.adjusted_r_squared == pytest.approx(1 - mse / (ss_total / (len(x) - 1)))
    assert result.coefficients[-1].confidence_interval == pytest.approx(
        (coefficients[-1] - stats.t.ppf(.95, df) * standard_errors[-1],
         coefficients[-1] + stats.t.ppf(.95, df) * standard_errors[-1])
    )
    loo = []
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        beta = np.linalg.lstsq(design[mask], y[mask], rcond=None)[0]
        loo.append(y[i] - design[i] @ beta)
    assert result.predicted_r_squared == pytest.approx(1 - np.sum(np.square(loo)) / ss_total)
    report = str(result)
    assert f"Model type: {'quadratic' if degree == 2 else 'cubic'}" in report
    assert f"Input^{degree}" in report
    assert "All non-constant polynomial coefficients = 0" in report
    assert "overall test does not establish that higher-order terms are needed" in report
    assert "statistically significant association between Input and Output" in report
    ax = result.fitted_line_plot()
    try:
        line = ax.lines[0]
        assert len(line.get_xdata()) == 201
        np.testing.assert_allclose(
            line.get_ydata(), np.polynomial.polynomial.polyval(line.get_xdata(), coefficients), atol=1e-12
        )
        assert f"Input^{degree}" in ax.get_title()
    finally:
        plt.close(ax.figure)


def test_polynomial_regression_lack_of_fit_and_unavailable_prediction():
    x = [0, 0, 1, 1, 2, 2, 3, 3]
    y = [2, 3, 1, 2, 2, 4, 6, 8]
    result = Analysis(y).linear_regression(x, degree=2)
    assert result.lack_of_fit is not None
    assert (result.lack_of_fit.df, result.lack_of_fit.pure_error_df) == (1, 4)
    assert result.lack_of_fit.pure_error_ss == pytest.approx(5)
    assert result.lack_of_fit.ss + result.lack_of_fit.pure_error_ss == pytest.approx(result.error_ss)
    high_leverage = Analysis([1, 2, 4, 7]).linear_regression([0, 0, 1, 2], degree=2)
    assert high_leverage.predicted_r_squared is None
    assert "Predicted R-Sq unavailable" in str(high_leverage)


def test_polynomial_regression_plot_with_large_predictor_offset():
    x = np.array([1e16 + offset for offset in range(0, 20, 2)])
    centered = x - x[0]
    y = 5 + centered + 0.2 * centered**2 + np.array([0.3, -0.5, 0.6, -0.2, 0.1, -0.3, 0.4, -0.4, 0.2, -0.1])
    result = Analysis(y).linear_regression(x, degree=2)
    expected = np.linalg.lstsq(np.vander(centered, 3, increasing=True), y, rcond=None)[0]
    assert result.coefficients[2].estimate == pytest.approx(expected[2])
    ax = result.fitted_line_plot()
    try:
        np.testing.assert_allclose(ax.lines[0].get_ydata()[[0, -1]], [result.fitted_values[0], result.fitted_values[-1]])
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("degree", [0, 4, 2.0, True, "quadratic"])
def test_regression_rejects_invalid_polynomial_degree(degree):
    with pytest.raises(ValueError, match="degree"):
        Analysis([1, 2, 3, 4, 5]).linear_regression([1, 2, 3, 4, 5], degree=degree)


def test_polynomial_regression_requires_sufficient_distinct_predictors():
    with pytest.raises(ValueError, match="at least 5 observations"):
        Analysis([1, 2, 3, 4]).linear_regression([0, 1, 2, 3], degree=3)
    with pytest.raises(ValueError, match="distinct"):
        Analysis([1, 2, 3, 4, 5, 6]).linear_regression([1, 1, 2, 2, 3, 3], degree=3)


@pytest.mark.parametrize(("response", "predictor", "kwargs"), [
    ([1, 2], [1, 2], {}),
    ([1, 2, 3], [1, 2], {}),
    ([1, 2, 3], [1, 1, 1], {}),
    ([1, 1, 1], [1, 2, 3], {}),
    ([1, 2, 3], [1, 2, float("nan")], {}),
    ([1, 2, 3], [1, 2, 3], {"confidence_level": 1}),
    ([1, 2, 3], [1, 2, 3], {"confidence_level": True}),
    ([1, 2, 3], [1, 2, 3], {"predictor_name": ""}),
])
def test_linear_regression_rejects_invalid_input(response, predictor, kwargs):
    with pytest.raises(ValueError):
        Analysis(response).linear_regression(predictor, **kwargs)


def test_spearman_correlation_matches_minitab_rank_example():
    first = [45, 78, 24, 51, 13, 13]
    second = [23, 25, 25, 25, 34, 30]
    result = Analysis(first).correlation_analysis(second, method="spearman", name1="A", name2="B")
    assert isinstance(result, CorrelationResult)
    pair = result.pairs[0]
    assert pair.coefficient == pytest.approx(-0.6776452139970671)
    assert pair.p_value == pytest.approx(0.1391205488215627)
    assert pair.confidence_interval == pytest.approx((-0.9692362994534909, 0.4053540247963388))
    report = str(result)
    assert "Null hypothesis" in report and "Alternative hypothesis" in report
    assert ("Conclusion (with 95% confidence): There is insufficient evidence of a rank association "
            "between A and B.") in report
    assert "Observed sample association: negative rank correlation." in report
    assert "small samples and ties" in report


def test_pearson_correlation_multiple_variables_matches_scipy():
    first = [2, 4, 5, 6, 8, 9, 11]
    second = [5, 8, 4, 10, 7, 12, 14]
    third = [11, 6, 8, 9, 5, 4, 2]
    result = Analysis(first).correlation_analysis(
        {"Second": second, "Third": third}, name1="First", confidence_level=0.90,
    )
    assert [(p.name1, p.name2) for p in result.pairs] == [
        ("First", "Second"), ("First", "Third"), ("Second", "Third"),
    ]
    for pair, (a, b) in zip(result.pairs, [(first, second), (first, third), (second, third)]):
        expected = stats.pearsonr(a, b)
        assert pair.coefficient == pytest.approx(expected.statistic)
        assert pair.p_value == pytest.approx(expected.pvalue)
        assert pair.confidence_interval == pytest.approx(expected.confidence_interval(0.90))
    assert "not adjusted for multiple comparisons" in str(result)
    assert str(result).count("Conclusion (with 90% confidence)") == 3
    assert str(result).endswith("Attention: correlation alone does not establish causation.")


def test_conclusion_displays_high_confidence_without_rounding_to_100_percent():
    result = Analysis([1, 2, 3, 4]).correlation_analysis([2, 3, 1, 4])
    report = str(replace(result, confidence_level=0.9999999999999999))
    assert "Conclusion (with 99.99999999999999% confidence)" in report


@pytest.mark.parametrize(("coefficient", "description"), [
    (-1.0, "perfect or near-perfect negative linear correlation"),
    (-0.8, "strong negative linear correlation"),
    (-0.799, "negative linear correlation"),
    (-0.2, "negative linear correlation"),
    (-0.199, "weak negative linear correlation"),
    (0.0, "zero observed linear correlation"),
    (0.199, "weak positive linear correlation"),
    (0.2, "positive linear correlation"),
    (0.799, "positive linear correlation"),
    (0.8, "strong positive linear correlation"),
    (1.0, "perfect or near-perfect positive linear correlation"),
])
def test_correlation_describes_sample_without_overstating_significance(coefficient, description):
    result = Analysis([1, 2, 3, 4]).correlation_analysis([2, 3, 1, 4])
    pair = replace(result.pairs[0], coefficient=coefficient, p_value=0.9)
    report = str(replace(result, pairs=(pair,)))
    assert f"Observed sample association: {description}." in report
    assert "insufficient evidence" in report


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlation_unavailable_intervals_and_significance_boundary(method):
    small = Analysis([1, 2, 3]).correlation_analysis([2, 3, 5], method=method)
    perfect = Analysis([1, 2, 3, 4, 5, 6]).correlation_analysis([2, 4, 6, 8, 10, 12], method=method)
    assert small.pairs[0].confidence_interval is None
    assert perfect.pairs[0].confidence_interval is None
    assert "unavailable" in str(perfect)
    pair = replace(perfect.pairs[0], p_value=1 - perfect.confidence_level)
    report = str(replace(perfect, pairs=(pair,)))
    relation = "linear" if method == "pearson" else "rank"
    assert f"Data has a statistically significant {relation} association with Data 2." in report
    assert "insufficient evidence" not in report


@pytest.mark.parametrize(("first", "second", "kwargs"), [
    ([1, 2], [2, 3], {}),
    ([1, 2, 3], [2, 3], {}),
    ([1, 1, 1], [1, 2, 3], {}),
    ([1, 2, 3], [1, 1, 1], {}),
    ([1, 2, 3], [1, 2, float("nan")], {}),
    ([1, 2, 3], [1, 2, 3], {"method": "kendall"}),
    ([1, 2, 3], [1, 2, 3], {"confidence_level": 1}),
    ([1, 2, 3], {}, {}),
    ([1, 2, 3], {"Data": [2, 3, 4]}, {}),
    ([1, 2, 3], {"B": [2, 3, 4]}, {"name2": "ignored"}),
    ([1, 2, 3], [2, 3, 4], {"name2": ""}),
])
def test_correlation_rejects_invalid_input(first, second, kwargs):
    with pytest.raises(ValueError):
        Analysis(first).correlation_analysis(second, **kwargs)


def test_moods_median_matches_minitab_fish_example():
    samples = [
        [22, 18, 22, 24, 16, 18, 19], [15, 21, 26, 16, 25, 17],
        [14, 28, 21, 19, 24, 23], [17, 18, 13, 20, 21, 18],
    ]
    labels = [38, 42, 46, 50]
    data = sum(samples, [])
    groups = [label for label, sample in zip(labels, samples) for _ in sample]
    result = Analysis(data).moods_median_test(groups, name="Weight", group_name="Temp")
    assert isinstance(result, MoodMedianResult)
    assert result.overall_median == 19
    assert result.statistic == pytest.approx(1.4384920634920635)
    assert result.p_value == pytest.approx(0.6965372971398871)
    assert result.degrees_of_freedom == 3
    assert [(g.n_lower, g.n_upper) for g in result.groups] == [(4, 3), (3, 3), (2, 4), (4, 2)]
    assert [g.median for g in result.groups] == [19, 19, 22, 18]
    assert [g.iqr for g in result.groups] == [4, 9.5, 7.25, 4.25]
    expected_ci = [(17.4667, 22.5333), (15.3571, 25.6429),
                   (15.7857, 26.5714), (14.4286, 20.6429)]
    for group, interval in zip(result.groups, expected_ci):
        assert group.confidence_interval == pytest.approx(interval, abs=0.00005)
        assert group.achieved_confidence == pytest.approx(0.95)
    report = str(result)
    assert "Null hypothesis" in report and "Alternative hypothesis" in report
    assert "insufficient evidence" in report and "Conclusion (with 95% confidence)" in report
    assert "minimum expected count" in report


@pytest.mark.parametrize("ties", ["below", "above"])
def test_moods_median_ties_match_scipy_without_continuity_correction(ties):
    samples = [[1, 2, 3, 3, 5], [2, 3, 4, 6, 7], [1, 3, 3, 8, 9]]
    result = Analysis(sum(samples, [])).moods_median_test(
        [label for label, sample in enumerate(samples) for _ in sample], ties=ties,
    )
    expected = stats.median_test(*samples, ties=ties, correction=False)
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert [g.n_lower for g in result.groups] == list(expected.table[1])
    assert [g.n_upper for g in result.groups] == list(expected.table[0])


def test_moods_median_small_groups_and_significance_boundary():
    result = Analysis([1, 2, 3, 4]).moods_median_test(["A", "A", "B", "B"])
    assert result.groups[0].confidence_interval == (1, 2)
    assert result.groups[0].achieved_confidence == pytest.approx(0.5)
    assert "achieved confidence different" in str(result)
    result = replace(result, p_value=1 - result.confidence_level)
    assert "sufficient evidence" in str(result)
    assert "insufficient evidence" not in str(result)


def test_moods_median_selects_exact_interval_when_confidence_is_attainable():
    result = Analysis([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]).moods_median_test(
        ["A"] * 6 + ["B"] * 6, confidence_level=0.96875,
    )
    assert result.groups[0].confidence_interval == (1, 6)
    assert result.groups[0].achieved_confidence == pytest.approx(0.96875)
    assert "achieved confidence different" not in str(result)
    assert "sufficient evidence" in str(result)
    assert "insufficient evidence" not in str(result)


@pytest.mark.parametrize(("data", "groups", "kwargs"), [
    ([1, 2, 3, 4], ["A"] * 4, {}),
    ([1, 2, 3], ["A", "B", "B"], {}),
    ([1, 2, 3, 4], ["A", "A", "B"], {}),
    ([1, 2, 3, 4], ["A", "A", "B", "B"], {"confidence_level": 1}),
    ([1, 2, 3, 4], ["A", "A", "B", "B"], {"ties": "ignore"}),
    ([1, 2, 3, 4], ["A", "A", "B", "B"], {"group_name": ""}),
    ([1, 1, 1, 1], ["A", "A", "B", "B"], {}),
])
def test_moods_median_rejects_invalid_input(data, groups, kwargs):
    with pytest.raises(ValueError):
        Analysis(data).moods_median_test(groups, **kwargs)


def test_equal_variances_matches_minitab_road_conditions_example():
    samples = [
        [4, 18, 8, 10], [23, 15, 21, 13], [16, 27, 23, 14],
        [6, 4, 13, 7], [2, 6, 8, 12], [20, 15, 8, 17],
    ]
    data = [value for sample in samples for value in sample]
    groups = [str(i) for i, sample in enumerate(samples) for _ in sample]
    result = Analysis(data).test_equal_variances(groups, name="Correction Time", group_name="Road")
    assert isinstance(result, EqualVariancesResult)
    comparison, levene, bartlett = result.tests
    assert comparison.p_value == pytest.approx(0.943, abs=0.0005)
    assert levene.statistic == pytest.approx(0.42, abs=0.005)
    assert levene.p_value == pytest.approx(0.830, abs=0.0005)
    assert (levene.df1, levene.df2) == (5, 18)
    assert bartlett.statistic == pytest.approx(
        stats.bartlett(*(np.asarray(sample, dtype=float) for sample in samples)).statistic
    )
    assert result.groups[0].confidence_interval == pytest.approx((0.52320, 194.630), abs=0.001)
    assert all(group.comparison_interval is not None for group in result.groups)
    report = str(result)
    assert "Correction Time by Road" in report
    assert "All variances are equal" in report
    assert "Multiple comparisons" not in report
    assert "Levene (any continuous distribution)" in report and "Bartlett (normal)" in report


def test_equal_variances_normal_range_extreme_tail():
    pairwise_union = math.comb(12, 2) * 2 * stats.norm.sf(16 / math.sqrt(2))
    assert _normal_range_sf(16, 12) == pytest.approx(pairwise_union, rel=1e-8)


@pytest.mark.parametrize("method", ["normal", "bonett"])
def test_equal_variances_plot_uses_selected_intervals(method):
    samples = [HOSPITAL_A[:12], HOSPITAL_B[:12], HOSPITAL_A[5:17]]
    data = [value for sample in samples for value in sample]
    groups = [label for label, sample in zip(["C", "A", "B"], samples) for _ in sample]
    result = Analysis(data).test_equal_variances(groups, group_name="Team", name="Rating")
    fig, ax = plt.subplots()
    try:
        assert result.std_dev_interval_plot(ax, method=method) is ax
        ordered = sorted(result.groups, key=lambda group: str(group.group))
        assert [label.get_text() for label in ax.get_yticklabels()] == ["A", "B", "C"]
        assert ax.get_ylabel() == "Team"
        assert "95% Bonferroni" in ax.get_xlabel() and method.lower() in ax.get_xlabel().lower()
        assert "Test for Equal Variances for Rating" == ax.get_title()
        for i, group in enumerate(ordered):
            segment = ax.collections[2 * i].get_segments()[0]
            if method == "bonett":
                expected = group.confidence_interval
            else:
                tail = 0.05 / (2 * len(ordered))
                df = group.n - 1
                expected = (
                    group.std_dev * math.sqrt(df / stats.chi2.isf(tail, df)),
                    group.std_dev * math.sqrt(df / stats.chi2.ppf(tail, df)),
                )
            assert segment[:, 0] == pytest.approx(expected)
        assert np.asarray(ax.collections[-1].get_offsets()[:, 0]) == pytest.approx(
            [g.std_dev for g in ordered]
        )
        legend = ax.texts[0].get_text()
        assert "Levene (any continuous distribution) Test" in legend
        assert "Bartlett (normal) Test" in legend
        assert "Multiple comparisons" not in legend
    finally:
        plt.close(fig)


def test_equal_variances_plot_marks_unavailable_intervals():
    result = Analysis(HOSPITAL_A + HOSPITAL_B).test_equal_variances(["A"] * 20 + ["B"] * 20)
    result = replace(result, groups=(replace(result.groups[0], confidence_interval=None), result.groups[1]))
    ax = result.std_dev_interval_plot(method="bonett")
    try:
        assert [label.get_text() for label in ax.get_yticklabels()] == ["A (CI unavailable)", "B"]
        assert len(ax.collections[-1].get_offsets()) == 2
        with pytest.raises(ValueError, match="method"):
            result.std_dev_interval_plot(ax, method="unknown")
    finally:
        plt.close(ax.figure)


def test_equal_variances_two_groups_reuses_two_variance_methods():
    values = HOSPITAL_A + HOSPITAL_B
    result = Analysis(values).test_equal_variances(["A"] * 20 + ["B"] * 20)
    pair = Analysis(HOSPITAL_A).two_variance_test(HOSPITAL_B)
    assert [test.method for test in result.tests] == ["Multiple comparisons", "Levene", "F"]
    assert result.tests[0].p_value == pytest.approx(pair.methods[1].p_value)
    assert result.tests[1].p_value == pytest.approx(pair.methods[2].p_value)
    assert result.tests[2].p_value == pytest.approx(pair.methods[0].p_value)
    assert "F (normal)" in str(result)
    ax = result.std_dev_interval_plot()
    try:
        assert "F (normal) Test" in ax.texts[0].get_text()
        assert "Multiple comparisons" not in ax.texts[0].get_text()
    finally:
        plt.close(ax.figure)


def test_equal_variances_unbalanced_comparison_p_value_matches_interval_overlap():
    samples = [HOSPITAL_A[:12], HOSPITAL_B[:15], HOSPITAL_A[5:20]]
    data = [value for sample in samples for value in sample]
    groups = [i for i, sample in enumerate(samples) for _ in sample]
    analysis = Analysis(data)
    result = analysis.test_equal_variances(groups)
    p = result.tests[0].p_value
    at_p = analysis.test_equal_variances(groups, confidence_level=1 - p)
    intervals = [g.comparison_interval for g in at_p.groups]
    gap = max(max(intervals[i][0] - intervals[j][1], intervals[j][0] - intervals[i][1])
              for i in range(3) for j in range(i + 1, 3))
    assert gap == pytest.approx(0, abs=1e-7)
    assert result.tests[1].p_value == pytest.approx(stats.levene(*samples, center="median").pvalue)


@pytest.mark.parametrize("data,groups,kwargs", [
    ([1, 2, 3], ["A", "A", "A"], {}),
    ([1, 2, 3], ["A", "A"], {}),
    ([1, 2, 3], ["A", "A", "B"], {}),
    ([1, 1, 2, 3], ["A", "A", "B", "B"], {}),
    (list(range(12)), ["A"] * 6 + ["B"] * 6, {"confidence_level": 1}),
    (list(range(12)), ["A"] * 6 + ["B"] * 6, {"group_name": ""}),
])
def test_equal_variances_rejects_invalid_input(data, groups, kwargs):
    with pytest.raises(ValueError):
        Analysis(data).test_equal_variances(groups, **kwargs)


def test_two_variance_minitab_hospital_example():
    result = Analysis(HOSPITAL_A).two_variance_test(
        HOSPITAL_B, name1="Hospital A", name2="Hospital B", normal=False
    )
    assert isinstance(result, TwoVarianceResult)
    assert result.ratio == pytest.approx(0.658241, abs=0.0000005)
    bonett, levene = result.methods
    assert bonett.confidence_interval == pytest.approx((0.372, 1.215), abs=0.0005)
    assert bonett.statistic == pytest.approx(2.09, abs=0.005)
    assert bonett.p_value == pytest.approx(0.148, abs=0.0005)
    assert levene.confidence_interval == pytest.approx((0.378, 1.296), abs=0.0005)
    assert levene.statistic == pytest.approx(1.60, abs=0.005)
    assert levene.p_value == pytest.approx(0.214, abs=0.0005)
    report = str(result)
    assert "Hospital A" in report and "Hospital B" in report
    assert "CI for sigma ratio" in report and "CI for variance ratio" in report
    assert "(0.372, 1.215)" in report


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_two_variance_f_test_matches_scipy(alternative):
    result = Analysis(HOSPITAL_A).two_variance_test(
        HOSPITAL_B[:-3], normal=True, alternative=alternative, hypothesized_ratio=0.8
    )
    method, = result.methods
    df1, df2 = 19, 16
    statistic = (result.ratio / 0.8) ** 2
    cdf, sf = stats.f.cdf(statistic, df1, df2), stats.f.sf(statistic, df1, df2)
    expected_p = (2 * min(cdf, sf) if alternative == "two-sided"
                  else cdf if alternative == "less" else sf)
    tail = 0.025 if alternative == "two-sided" else 0.05
    expected_ci = (
        0.0 if alternative == "less" else result.ratio / math.sqrt(stats.f.isf(tail, df1, df2)),
        math.inf if alternative == "greater" else result.ratio / math.sqrt(stats.f.ppf(tail, df1, df2)),
    )
    assert method.statistic == pytest.approx(statistic)
    assert method.p_value == pytest.approx(expected_p)
    assert method.confidence_interval == pytest.approx(expected_ci)


@pytest.mark.parametrize("alternative,reverse", [
    ("two-sided", "two-sided"), ("less", "greater"), ("greater", "less"),
])
def test_two_variance_unbalanced_swapping_samples(alternative, reverse):
    x, y = HOSPITAL_A, HOSPITAL_B[:-3]
    original = Analysis(x).two_variance_test(y, alternative=alternative, hypothesized_ratio=0.8, normal=False)
    swapped = Analysis(y).two_variance_test(x, alternative=reverse, hypothesized_ratio=1.25, normal=False)
    for left, right in zip(original.methods, swapped.methods):
        assert left.p_value == pytest.approx(right.p_value)
        lo, hi = left.confidence_interval
        swapped_lo, swapped_hi = right.confidence_interval
        assert swapped_lo == pytest.approx(0 if math.isinf(hi) else 1 / hi)
        assert swapped_hi == pytest.approx(math.inf if lo == 0 else 1 / lo)
    assert original.methods[0].statistic is None


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_two_variance_levene_matches_anova_on_median_deviations(alternative):
    x, y = np.array(HOSPITAL_A), np.array(HOSPITAL_B[:-3])
    ratio = 0.8
    result = Analysis(x).two_variance_test(y, alternative=alternative, hypothesized_ratio=ratio)
    method = next(item for item in result.methods if item.name == "Levene")
    expected = stats.ttest_ind(
        abs(x - np.median(x)), ratio * abs(y - np.median(y)),
        equal_var=True, alternative=alternative,
    )
    assert method.statistic == pytest.approx(expected.statistic**2)
    assert method.p_value == pytest.approx(expected.pvalue)
    assert ("CI" if alternative == "two-sided" else
            "Upper Bound" if alternative == "less" else "Lower Bound") in str(result)


def test_two_variance_reports_nonexistent_levene_bound():
    result = Analysis([0, 0, 0, 0, 0, 100]).two_variance_test(
        [1, 2, 3, 4, 5, 6], alternative="greater"
    )
    assert math.isnan(result.methods[2].confidence_interval[0])
    tests_table = str(result).split("\nTests\n", 1)[1].split("\n\nConclusions", 1)[0]
    levene_row = next(line for line in tests_table.splitlines() if line.startswith("Levene"))
    assert "N/A" in levene_row


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize("normal", [None, False])
def test_two_variance_unbalanced_confidence_limits_invert_test(alternative, normal):
    analysis = Analysis(HOSPITAL_A)
    sample = HOSPITAL_B[:-3]
    original = analysis.two_variance_test(sample, alternative=alternative, normal=normal)
    for method in original.methods:
        for bound in method.confidence_interval:
            if bound == 0 or math.isinf(bound):
                continue
            at_bound = analysis.two_variance_test(
                sample, alternative=alternative, hypothesized_ratio=bound, normal=normal
            )
            corresponding = next(item for item in at_bound.methods if item.name == method.name)
            assert corresponding.p_value == pytest.approx(0.05, abs=1e-9)


@pytest.mark.parametrize("x,y,kwargs", [
    ([1, 2], [1, 2], {}),
    ([1] * 8, list(range(8)), {}),
    (list(range(8)), list(range(8)), {"hypothesized_ratio": 0}),
    (list(range(8)), list(range(8)), {"hypothesized_ratio": True}),
    (list(range(8)), list(range(8)), {"hypothesized_ratio": 1e200}),
    (list(range(8)), list(range(8)), {"alternative": "invalid"}),
    (list(range(8)), list(range(8)), {"confidence_level": 1}),
    (list(range(8)), list(range(8)), {"confidence_level": 0.4, "alternative": "less"}),
    (list(range(8)), list(range(8)), {"normal": "yes"}),
    (list(range(8)), list(range(8)), {"name2": ""}),
])
def test_two_variance_rejects_invalid_input(x, y, kwargs):
    with pytest.raises(ValueError):
        Analysis(x).two_variance_test(y, **kwargs)


def test_two_variance_example_19_default_report():
    team1 = [
        65.1337, 81.3649, 85.3994, 79.0969, 74.6989, 87.5278, 84.9235,
        83.3616, 89.2152, 78.9118, 85.5898, 85.4641, 80.4421, 76.1071,
        83.3892, 80.6246, 74.2252, 83.6343, 75.082, 81.1887,
    ]
    team2 = [
        46.8626, 31.1391, 55.2105, 24.207, 43.4129, 47.8785, 39.7271,
        47.8297, 52.3724, 35.8681, 30.0285, 44.7515, 34.6462, 25.1249,
        30.4433, 66.9194, 44.7991, 40.043, 37.3004, 36.9671,
    ]
    result = Analysis(team1).two_variance_test(team2, name1="KTS - Team 01", name2="KTS - Team 02")
    f_test, bonett, levene = result.methods
    assert [f_test.name, bonett.name, levene.name] == ["F", "Bonett", "Levene"]
    assert bonett.confidence_interval == pytest.approx((0.260, 0.965), abs=0.0005)
    assert bonett.statistic == pytest.approx(4.22, abs=0.005)
    assert bonett.p_value == pytest.approx(0.040, abs=0.0005)
    assert f_test.confidence_interval == pytest.approx((0.336, 0.850), abs=0.0005)
    assert f_test.statistic == pytest.approx(0.29, abs=0.005)
    assert f_test.p_value == pytest.approx(0.009, abs=0.0005)
    assert (f_test.df1, f_test.df2) == (19, 19)
    assert levene.confidence_interval == pytest.approx((0.286, 0.886), abs=0.0005)
    assert levene.statistic == pytest.approx(5.86, abs=0.005)
    assert levene.p_value == pytest.approx(0.020, abs=0.0005)
    assert (levene.df1, levene.df2) == (1, 38)
    report = str(result)
    assert "Null hypothesis         Variance(KTS - Team 01) / Variance(KTS - Team 02) = 1" in report
    assert "Alternative hypothesis  Variance(KTS - Team 01) / Variance(KTS - Team 02) not = 1" in report
    assert "Significance level      Alpha = 0.05" in report
    assert "Ratio of standard deviations = 0.535" in report
    assert "Ratio of variances = 0.286" in report
    assert "(0.113, 0.722)" in report and "(0.082, 0.784)" in report
    assert "F (normal): Assumes normal data" in report
    assert "Levene (any continuous distribution): Uses deviations" in report
    assert "(0.068, 0.932)" in report
    assert "Bonett (any continuous distribution): For continuous data" in report
    rows = report.split("\nTests\n")[1].splitlines()
    assert any(line.startswith("F (normal)") for line in rows)
    assert any(line.startswith("Bonett (any continuous distribution)") for line in rows)
    assert any(line.startswith("Levene (any continuous distribution)") for line in rows)


def test_two_variance_report_hypothesis_uses_squared_ratio():
    result = Analysis(HOSPITAL_A).two_variance_test(
        HOSPITAL_B, hypothesized_ratio=2, alternative="greater"
    )
    report = str(result)
    assert "Variance(Data) / Variance(Data 2) = 4" in report
    assert "Variance(Data) / Variance(Data 2) > 4" in report
    assert "95% Lower Bound" in report


def test_two_variance_default_reports_unavailable_bonett_for_small_samples():
    result = Analysis([1, 2, 4]).two_variance_test([1, 3, 7])
    assert [method.name for method in result.methods] == ["F", "Bonett", "Levene"]
    assert result.methods[1].p_value is None
    assert result.methods[1].confidence_interval is None
    assert "Bonett unavailable:" in str(result) and "at least 6" in str(result)
    with pytest.raises(ValueError, match="at least 6"):
        Analysis([1, 2, 4]).two_variance_test([1, 3, 7], normal=False)


def test_two_variance_default_reports_unsupported_bonett_confidence_level():
    analysis = Analysis([1, 2, 3, 4, 5, 6])
    kwargs = {"confidence_level": 1 - 1e-10}
    result = analysis.two_variance_test([1, 3, 4, 8, 9, 10], **kwargs)
    assert result.methods[1].confidence_interval is None
    assert "Bonett unavailable: confidence level" in str(result)
    assert result.methods[0].p_value is not None
    assert result.methods[2].p_value is not None
    with pytest.raises(ValueError, match="confidence level"):
        analysis.two_variance_test([1, 3, 4, 8, 9, 10], normal=False, **kwargs)


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_two_variance_default_combines_existing_methods(alternative):
    analysis = Analysis(HOSPITAL_A)
    kwargs = {"alternative": alternative, "hypothesized_ratio": 0.8}
    combined = analysis.two_variance_test(HOSPITAL_B[:-3], **kwargs)
    f_only = analysis.two_variance_test(HOSPITAL_B[:-3], normal=True, **kwargs)
    robust = analysis.two_variance_test(HOSPITAL_B[:-3], normal=False, **kwargs)
    assert combined.methods == f_only.methods + robust.methods
    report = str(combined)
    assert "F (normal):" in report
    assert "Bonett (any continuous distribution):" in report
    assert "Levene (any continuous distribution):" in report
    assert "F (normal)" in str(f_only)
    assert "Bonett (any continuous distribution)" in str(robust)
    assert "Levene (any continuous distribution)" in str(robust)


def test_one_sample_sign_matches_minitab_example():
    values = [17.1, 17.2, 17.4, 17.5, 17.6, 17.7, 17.7, 17.9, 18.1, 19, 19.1, 19.2]
    result = Analysis(values).one_sample_sign_test(18, name="%Chromium")
    assert isinstance(result, OneSampleSignResult)
    assert (result.n, result.n_less, result.n_equal, result.n_greater) == (12, 8, 0, 4)
    assert result.median == pytest.approx(17.7)
    assert result.p_value == pytest.approx(0.3876953125)
    inner, interpolated, outer = result.confidence_intervals
    assert inner.bounds == pytest.approx((17.5, 18.1))
    assert inner.confidence_level == pytest.approx(0.85400390625)
    assert inner.positions == (4, 9)
    assert interpolated.bounds == pytest.approx((17.4263, 18.7632), abs=0.0001)
    assert interpolated.confidence_level == 0.95
    assert interpolated.positions is None
    assert outer.bounds == pytest.approx((17.4, 19))
    assert outer.confidence_level == pytest.approx(0.96142578125)
    report = str(result)
    assert "1-Sample Sign: %Chromium" in report
    assert "0.388" in report and "Interpolation" in report and "96.14%" in report


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_one_sample_sign_excludes_ties_and_respects_alternative(alternative):
    data = [1, 2, 3, 3, 4, 5, 6]
    result = Analysis(data).one_sample_sign_test(3, alternative=alternative)
    assert (result.n_less, result.n_equal, result.n_greater) == (2, 2, 3)
    assert result.p_value == pytest.approx(stats.binomtest(3, 5, 0.5, alternative=alternative).pvalue)
    assert result.p_value_method == "exact binomial"


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_one_sample_sign_large_sample_uses_continuity_correction(alternative):
    result = Analysis([-1] * 20 + [0] * 10 + [1] * 31).one_sample_sign_test(0, alternative=alternative)
    scale = math.sqrt(51 / 4)
    expected = {
        "two-sided": 2 * stats.norm.cdf((20 + 0.5 - 51 / 2) / scale),
        "less": stats.norm.cdf((31 + 0.5 - 51 / 2) / scale),
        "greater": stats.norm.sf((31 - 0.5 - 51 / 2) / scale),
    }
    assert result.p_value == pytest.approx(expected[alternative])
    assert result.p_value_method == "normal approximation with continuity correction"
    exact = Analysis([-1] * 20 + [0] * 10 + [1] * 30).one_sample_sign_test(0)
    assert exact.p_value == pytest.approx(stats.binomtest(30, 50, 0.5).pvalue)
    assert exact.p_value_method == "exact binomial"


def test_one_sample_sign_unavailable_results_and_small_sample():
    result = Analysis([3, 3]).one_sample_sign_test(3)
    assert result.p_value is None
    assert result.n_equal == 2
    assert result.confidence_intervals[-1].bounds == (-math.inf, math.inf)
    assert result.confidence_intervals[-1].confidence_level == 1
    assert "all observations equal" in str(result)
    assert "cannot be interpolated" in str(result)
    assert "Conclusion unavailable because the p-value is unavailable." in str(result)
    single = Analysis([5]).one_sample_sign_test(4)
    assert single.p_value == 1
    assert single.confidence_intervals[-1].bounds == (-math.inf, math.inf)
    low_confidence = Analysis([1, 2, 3, 4]).one_sample_sign_test(2, confidence_level=0.1)
    assert low_confidence.confidence_intervals[0].bounds == (2, 3)
    assert low_confidence.confidence_intervals[0].confidence_level == pytest.approx(0.375)


@pytest.mark.parametrize("alternative,relation", [
    ("two-sided", "different from"), ("less", "less than"), ("greater", "greater than"),
])
def test_one_sample_sign_conclusion(alternative, relation):
    result = Analysis([1, 2, 3, 4, 5]).one_sample_sign_test(
        3, alternative=alternative, confidence_level=0.9, name="Sample"
    )
    report = str(replace(result, p_value=0.05))
    assert "Null hypothesis         Median = 3" in report
    assert f"Conclusion (with 90% confidence): There is sufficient evidence to conclude that the population median of Sample is {relation} 3." in report
    assert "insufficient evidence" in str(replace(result, p_value=0.2))


@pytest.mark.parametrize("median,kwargs", [
    (float("nan"), {}), (True, {}), (0, {"alternative": "invalid"}),
    (0, {"confidence_level": 1}), (0, {"confidence_level": False}),
    (0, {"name": ""}), (0, {"name": "a\nb"}),
])
def test_one_sample_sign_rejects_invalid_input(median, kwargs):
    with pytest.raises(ValueError):
        Analysis([1, 2]).one_sample_sign_test(median, **kwargs)


def test_one_sample_t_test_two_sided():
    result = Analysis([1, 2, 3, 4, 5]).one_sample_t_test(2)
    assert result.n == 5
    assert result.mean == pytest.approx(3)
    assert result.std_dev == pytest.approx(math.sqrt(2.5))
    assert result.standard_error == pytest.approx(math.sqrt(0.5))
    assert result.hypothesized_mean == 2
    assert result.degrees_of_freedom == 4
    assert result.statistic == pytest.approx(1.414213562373095)
    assert result.p_value == pytest.approx(0.2301996410804989)
    assert result.confidence_interval == pytest.approx((1.0367568385, 4.9632431615))


@pytest.mark.parametrize("alternative,p_value,interval", [
    ("less", 0.8849001794597505, (-math.inf, 4.507443319062323)),
    ("greater", 0.11509982054024945, (1.4925566809376771, math.inf)),
])
def test_one_sample_t_test_one_sided(alternative, p_value, interval):
    result = Analysis([1, 2, 3, 4, 5]).one_sample_t_test(2, alternative=alternative)
    assert result.alternative == alternative
    assert result.p_value == pytest.approx(p_value)
    assert result.confidence_interval == pytest.approx(interval)


def test_one_sample_t_test_confidence_level():
    analysis = Analysis([1, 2, 3, 4, 5])
    low, high = analysis.one_sample_t_test(2, confidence_level=0.90).confidence_interval
    assert (low, high) == pytest.approx((1.4925566809, 4.5074433191))


def test_one_sample_t_test_minitab_output_from_excel(tmp_path):
    path = tmp_path / "input.xlsx"
    pd.DataFrame({"Speed": [1, 2, 3, 4, 5]}).to_excel(path, index=False)
    result = Analysis.from_excel(path, column="Speed").one_sample_t_test(2, alternative="greater")
    assert str(result) == (
        "One-Sample T: Speed\n\n"
        "Test of mu = 2 vs > 2\n"
        "Null hypothesis         mu = 2\n"
        "Alternative hypothesis  mu > 2\n\n"
        "                                   95% Lower\n"
        "Variable  N  Mean  StDev  SE Mean      Bound     T      P\n"
        "Speed     5  3.00   1.58     0.71       1.49  1.41  0.115\n\n"
        "Conclusion (with 95% confidence): There is insufficient evidence "
        "to conclude that the population mean of Speed is greater than 2.0."
    )
    assert result.p_value == pytest.approx(0.11509982054024945)


def test_one_sample_t_test_display_other_alternatives():
    analysis = Analysis([1, 2, 3, 4, 5])
    assert "90% CI" in str(analysis.one_sample_t_test(2, confidence_level=0.9, name="Output"))
    assert "One-Sample T: Output" in str(analysis.one_sample_t_test(2, name="Output"))
    assert "95% Upper" in str(analysis.one_sample_t_test(2, alternative="less"))
    assert "vs < 2" in str(analysis.one_sample_t_test(2, alternative="less"))


@pytest.mark.parametrize("alternative,mean,expected", [
    ("less", 4, "There is sufficient evidence to conclude that the population mean of Data is less than 4.0"),
    ("greater", 2, "There is sufficient evidence to conclude that the population mean of Data is greater than 2.0"),
    ("two-sided", 1, "There is sufficient evidence to conclude that the population mean of Data is different from 1.0"),
    ("less", 2, "There is insufficient evidence to conclude that the population mean of Data is less than 2.0"),
    ("two-sided", 2, "There is insufficient evidence to conclude that the population mean of Data is different from 2.0"),
])
def test_one_sample_t_test_conclusion(alternative, mean, expected):
    result = Analysis([1, 2, 3, 4, 5]).one_sample_t_test(
        mean, alternative=alternative, confidence_level=0.8
    )
    assert f"\n\nConclusion (with 80% confidence): {expected}." in str(result)


@pytest.mark.parametrize("data,mean,kwargs", [
    ([1], 0, {}),
    ([1, 1], 0, {}),
    ([1, 2], float("nan"), {}),
    ([1, 2], float("inf"), {}),
    ([1, 2], True, {}),
    ([1, 2], 0, {"alternative": "invalid"}),
    ([1, 2], 0, {"confidence_level": 0}),
    ([1, 2], 0, {"confidence_level": 1}),
    ([1, 2], 0, {"confidence_level": 95}),
    ([1, 2], 0, {"confidence_level": float("nan")}),
    ([1, 2], 0, {"confidence_level": True}),
    ([1, 2], 0, {"name": ""}),
    ([1, 2], 0, {"name": "a\nb"}),
])
def test_one_sample_t_test_rejects_invalid_input(data, mean, kwargs):
    with pytest.raises(ValueError):
        Analysis(data).one_sample_t_test(mean, **kwargs)


def test_one_variance_test_matches_chi_square_and_formats_output():
    data = [1, 2, 3, 4, 5]
    result = Analysis(data).one_variance_test(1.5, name="Measurement")
    variance = np.var(data, ddof=1)
    expected_statistic = (len(data) - 1) * variance / 1.5**2
    expected_p_value = 2 * min(
        stats.chi2.cdf(expected_statistic, len(data) - 1),
        stats.chi2.sf(expected_statistic, len(data) - 1),
    )
    expected_interval = (
        np.sqrt((len(data) - 1) * variance / stats.chi2.ppf(0.975, len(data) - 1)),
        np.sqrt((len(data) - 1) * variance / stats.chi2.ppf(0.025, len(data) - 1)),
    )

    assert isinstance(result, OneVarianceResult)
    assert result.n == 5
    assert result.std_dev == pytest.approx(np.std(data, ddof=1))
    assert result.variance == pytest.approx(variance)
    assert result.hypothesized_std_dev == 1.5
    assert result.statistic == pytest.approx(expected_statistic)
    assert result.degrees_of_freedom == 4
    assert result.p_value == pytest.approx(expected_p_value)
    assert result.confidence_interval == pytest.approx(expected_interval)
    assert result.bonett_confidence_interval == pytest.approx(
        (0.8090181176, 5.0824490855)
    )
    assert result.bonett_p_value == pytest.approx(0.7904861121)
    assert "1-Variance Test: Measurement" in str(result)
    assert "Test of sigma = 1.5 vs not = 1.5" in str(result)
    assert "Descriptive Statistics" in str(result)
    assert "95% CI for sigma" in str(result)
    assert "Chi-Square" in str(result)
    assert "Bonett" in str(result)
    assert "Test Statistic" in str(result)


@pytest.mark.parametrize("alternative", ["less", "greater"])
def test_one_variance_test_one_sided(alternative):
    data = [1, 2, 3, 4, 5]
    result = Analysis(data).one_variance_test(
        1.5, alternative=alternative, confidence_level=0.9,
    )
    degrees_of_freedom = len(data) - 1
    statistic = degrees_of_freedom * np.var(data, ddof=1) / 1.5**2
    std_dev = np.std(data, ddof=1)
    if alternative == "less":
        assert result.p_value == pytest.approx(stats.chi2.cdf(statistic, degrees_of_freedom))
        assert result.confidence_interval[0] == 0
        assert result.confidence_interval[1] == pytest.approx(
            std_dev * np.sqrt(degrees_of_freedom / stats.chi2.ppf(0.1, degrees_of_freedom))
        )
        assert "90% Upper Bound for sigma" in str(result)
    else:
        assert result.p_value == pytest.approx(stats.chi2.sf(statistic, degrees_of_freedom))
        assert result.confidence_interval[0] == pytest.approx(
            std_dev * np.sqrt(degrees_of_freedom / stats.chi2.ppf(0.9, degrees_of_freedom))
        )
        assert result.confidence_interval[1] == math.inf
        assert "90% Lower Bound for sigma" in str(result)


@pytest.mark.parametrize(
    "alternative,hypothesized_std_dev,interval,p_value",
    [
        ("less", 2, (0.0, 2.9963905701), 0.2907356589),
        ("greater", 2, (1.1218888405, math.inf), 0.9742317838),
        ("less", 1, (0.0, 2.9963905701), 0.9321681210),
    ],
)
def test_one_variance_test_bonett_one_sided_results(
    alternative, hypothesized_std_dev, interval, p_value,
):
    result = Analysis([1, 2, 3, 4, 5]).one_variance_test(
        hypothesized_std_dev,
        alternative=alternative,
        confidence_level=0.9,
    )
    assert result.bonett_confidence_interval == pytest.approx(interval)
    assert result.bonett_p_value == pytest.approx(p_value)


@pytest.mark.parametrize(
    "alternative,interval_heading,bonett,chi_square",
    [
        ("greater", "95% Lower Bound",
         ("0.96", "0.92"), ("1.03", "1.05")),
        ("less", "95% Upper Bound",
         ("3.88", "15.07"), ("3.75", "14.07")),
        ("two-sided", "95% CI",
         ("(0.81, 5.08)", "(0.65, 25.83)"),
         ("(0.95, 4.54)", "(0.90, 20.64)")),
    ],
)
def test_one_variance_report_shows_intervals_by_method(
    alternative, interval_heading, bonett, chi_square,
):
    report = str(Analysis([1, 2, 3, 4, 5]).one_variance_test(
        1.5, alternative=alternative,
    ))
    descriptive, test = report.split("\n\nTest\n")
    test = test.split("\n\nConclusions", 1)[0]
    assert descriptive.endswith(
        "Variable  N  StDev  Variance\n"
        "Data      5   1.58      2.50"
    )
    headers, bonett_row, chi_square_row = (
        re.split(r"\s{2,}", line.strip()) for line in test.splitlines()
    )
    assert headers[:3] == [
        "Method", f"{interval_heading} for sigma", f"{interval_heading} for variance",
    ]
    assert bonett_row[:3] == ["Bonett (any continuous distribution)", *bonett]
    assert chi_square_row[:3] == ["Chi-Square (normal)", *chi_square]


def test_one_variance_report_shows_named_variable_in_descriptive_table():
    result = Analysis([1, 2, 3, 4, 5]).one_variance_test(1.5, name="AHT Data")
    assert (
        "Variable  N  StDev  Variance\n"
        "AHT Data  5   1.58      2.50"
    ) in str(result)


def test_one_variance_test_bonett_interval_unavailable_for_small_sample():
    result = Analysis([1, 2]).one_variance_test(1, confidence_level=0.99)
    assert result.bonett_confidence_interval is None
    bonett_row = next(line for line in str(result).splitlines() if line.startswith("Bonett"))
    assert re.split(r"\s{2,}", bonett_row)[:3] == [
        "Bonett (any continuous distribution)", "N/A", "N/A",
    ]
    assert "Bonett (any continuous distribution): Conclusion unavailable" in str(
        replace(result, bonett_p_value=None)
    )


def test_variance_reports_conclude_separately_for_each_method():
    single = Analysis([1, 2, 3, 4, 5]).one_variance_test(2, alternative="less", confidence_level=0.9)
    single = replace(single, bonett_p_value=0.01, p_value=0.2)
    report = str(single)
    assert "Conclusions (with 90% confidence)" in report
    assert "Null hypothesis         sigma = 2" in report
    assert "Alternative hypothesis  sigma < 2" in report
    assert "Bonett (any continuous distribution): There is sufficient evidence" in report
    assert "Chi-Square (normal): There is insufficient evidence" in report
    assert "population standard deviation of Data is less than 2" in report

    pair = Analysis(HOSPITAL_A).two_variance_test(HOSPITAL_B, alternative="greater", confidence_level=0.9)
    pair = replace(pair, methods=(
        replace(pair.methods[0], p_value=0.01),
        replace(pair.methods[1], p_value=None),
        replace(pair.methods[2], p_value=0.2),
    ))
    report = str(pair)
    assert "Conclusions (with 90% confidence)" in report
    assert "F (normal): There is sufficient evidence" in report
    assert "Bonett (any continuous distribution): Conclusion unavailable" in report
    assert "Levene (any continuous distribution): There is insufficient evidence" in report
    assert "Variance(Data) / Variance(Data 2) is greater than 1" in report

    groups = Analysis(HOSPITAL_A + HOSPITAL_B).test_equal_variances(["A"] * 20 + ["B"] * 20)
    groups = replace(groups, tests=(
        groups.tests[0], replace(groups.tests[1], p_value=0.01),
        replace(groups.tests[2], p_value=0.2),
    ))
    report = str(groups)
    assert "Conclusions (with 95% confidence)" in report
    assert "Levene (any continuous distribution): There is sufficient evidence" in report
    assert "F (normal): There is insufficient evidence" in report
    assert "Multiple comparisons" not in report


@pytest.mark.parametrize("kind", ["one", "two", "paired"])
def test_t_test_explicit_hypotheses_and_threshold(kind):
    if kind == "one":
        result = Analysis([1, 2, 3, 4]).one_sample_t_test(2, alternative="greater")
        alternative = "Alternative hypothesis  mu > 2"
    elif kind == "two":
        result = Analysis([1, 2, 3, 4]).two_sample_t_test([2, 3, 4, 5], alternative="greater")
        alternative = "Alternative hypothesis  Difference > 0"
    else:
        result = Analysis([1, 2, 3, 4]).paired_t_test([2, 4, 4, 6], alternative="greater")
        alternative = "Alternative hypothesis  Mean difference > 0"
    report = str(replace(result, p_value=1 - result.confidence_level))
    assert "Null hypothesis" in report and alternative in report
    assert "Conclusion (with 95% confidence)" in report
    assert "There is sufficient evidence" in report


@pytest.mark.parametrize("data,hypothesized_std_dev,kwargs", [
    ([1], 1, {}),
    ([1, 1], 1, {}),
    ([1, 2], 0, {}),
    ([1, 2], -1, {}),
    ([1, 2], float("nan"), {}),
    ([1, 2], float("inf"), {}),
    ([1, 2], True, {}),
    ([1, 2], 1, {"alternative": "invalid"}),
    ([1, 2], 1, {"confidence_level": 0}),
    ([1, 2], 1, {"confidence_level": 1}),
    ([1, 2], 1, {"confidence_level": float("nan")}),
    ([1, 2], 1, {"confidence_level": True}),
    ([1, 2], 1, {"name": ""}),
    ([1, 2], 1, {"name": "a\nb"}),
])
def test_one_variance_test_rejects_invalid_input(data, hypothesized_std_dev, kwargs):
    with pytest.raises(ValueError):
        Analysis(data).one_variance_test(hypothesized_std_dev, **kwargs)


def test_mann_whitney_matches_minitab_example():
    result = Analysis([22, 24, 25, 29, 30]).mann_whitney_test(
        [16, 21, 22, 23], name1="C1", name2="C2"
    )
    assert isinstance(result, MannWhitneyResult)
    assert (result.n1, result.n2, result.median1, result.median2) == (5, 4, 25, 21.5)
    assert result.difference == 6
    assert result.confidence_interval == (0, 13)
    assert result.achieved_confidence == pytest.approx(0.9626635841)
    assert result.w_statistic == 33.5
    assert result.u_statistic == 18.5
    assert result.p_value_unadjusted == pytest.approx(0.05004, abs=0.00001)
    assert result.p_value == pytest.approx(0.049, abs=0.0005)
    assert result.has_ties
    report = str(result)
    assert "Mann-Whitney: C1, C2" in report
    assert "Not adjusted for ties" in report and "Adjusted for ties" in report
    assert "96.27%" in report and "(0.0000, 13.0000)" in report
    assert (
        "Conclusion (with 95% confidence): There is sufficient evidence to conclude that "
        "the distributions of C1 and C2 differ."
    ) in report


@pytest.mark.parametrize("alternative,conclusion", [
    ("two-sided", "the distributions of First and Second differ"),
    ("less", "values from First tend to be lower than those from Second"),
    ("greater", "values from First tend to be higher than those from Second"),
])
@pytest.mark.parametrize("p_value,evidence", [(0.01, "sufficient"), (0.2, "insufficient")])
def test_mann_whitney_conclusion_respects_alternative_and_significance(alternative, conclusion, p_value, evidence):
    result = Analysis([1, 2, 4]).mann_whitney_test(
        [2, 3, 5], alternative=alternative, confidence_level=0.9, name1="First", name2="Second",
    )
    result = replace(result, p_value=p_value, p_value_unadjusted=1 - p_value)
    assert (
        f"Conclusion (with 90% confidence): There is {evidence} evidence to conclude that {conclusion}."
        in str(result)
    )


def test_mann_whitney_conclusion_rejects_at_significance_threshold():
    result = Analysis([1, 2, 3]).mann_whitney_test([4, 5, 6])
    assert "There is sufficient evidence" in str(replace(result, p_value=1 - result.confidence_level))


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_mann_whitney_matches_scipy_asymptotic_with_and_without_ties(alternative):
    first = [1, 2, 4, 5, 8, 11]
    for second in ([0, 3, 6, 7, 9], [0, 2, 3, 4, 9]):
        result = Analysis(first).mann_whitney_test(second, alternative=alternative)
        expected = stats.mannwhitneyu(first, second, method="asymptotic", alternative=alternative)
        assert result.u_statistic == expected.statistic
        assert result.p_value == pytest.approx(expected.pvalue)
        assert result.has_ties == (second[1] == 2)
        if alternative == "less":
            assert result.confidence_interval[0] == -math.inf
            assert "Upper Bound" in str(result)
        elif alternative == "greater":
            assert result.confidence_interval[1] == math.inf
            assert "Lower Bound" in str(result)


def test_mann_whitney_swap_samples_and_small_sample_interval():
    first = [1, 2, 4, 5, 8, 11]
    second = [0, 3, 6, 7, 9]
    forward = Analysis(first).mann_whitney_test(second, alternative="greater")
    reverse = Analysis(second).mann_whitney_test(first, alternative="less")
    assert forward.p_value == pytest.approx(reverse.p_value)
    assert forward.difference == pytest.approx(-reverse.difference)
    assert forward.confidence_interval[0] == pytest.approx(-reverse.confidence_interval[1])
    small = Analysis([1, 2]).mann_whitney_test([3, 4])
    assert small.confidence_interval == (-math.inf, math.inf)
    assert small.achieved_confidence == 1


def test_mann_whitney_very_low_one_sided_confidence():
    result = Analysis([1, 2]).mann_whitney_test(
        [3, 4], alternative="less", confidence_level=1e-20
    )
    assert result.confidence_interval == (-math.inf, -3)
    assert result.achieved_confidence > 0


@pytest.mark.parametrize("first,second,kwargs", [
    ([1], [1, 2], {}),
    ([1, 2], [1], {}),
    ([1, 1], [1, 1], {}),
    ([1, 2], [3, float("nan")], {}),
    ([1, 2], [3, 4], {"alternative": "invalid"}),
    ([1, 2], [3, 4], {"confidence_level": 1}),
    ([1, 2], [3, 4], {"name1": ""}),
    ([1, 2], [3, 4], {"name2": "A\nB"}),
    ([1, 2], [3, 4], {"name2": None}),
    ([1e308, 1e308], [-1e308, -1e308], {}),
])
def test_mann_whitney_rejects_invalid_input(first, second, kwargs):
    with pytest.raises(ValueError):
        Analysis(first).mann_whitney_test(second, **kwargs)


def test_two_sample_t_test_welch_matches_scipy():
    first = Analysis([1, 2, 3, 4, 8])
    second = [2, 3, 5, 7, 11, 13]
    result = first.two_sample_t_test(second)
    expected = stats.ttest_ind([1, 2, 3, 4, 8], second, equal_var=False)
    assert result.n1 == 5
    assert result.n2 == 6
    assert result.mean_difference == pytest.approx(np.mean([1, 2, 3, 4, 8]) - np.mean(second))
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    variance1 = np.var([1, 2, 3, 4, 8], ddof=1) / 5
    variance2 = np.var(second, ddof=1) / 6
    expected_df = (variance1 + variance2) ** 2 / (
        variance1**2 / 4 + variance2**2 / 5
    )
    assert result.degrees_of_freedom == pytest.approx(expected_df)
    assert result.confidence_interval[0] < result.mean_difference < result.confidence_interval[1]
    assert not result.equal_var
    assert "Welch method used; equal variances are not assumed." in str(result)
    assert "Two-Sample T-Test and CI: Data, Data 2" in str(result)
    assert (
        "There is insufficient evidence to conclude that the population means "
        "of Data and Data 2 are different."
    ) in str(result)


def test_two_sample_t_test_pooled_and_one_sided():
    result = Analysis([1, 2, 3, 4, 5]).two_sample_t_test(
        [2, 3, 4, 5, 6], equal_var=True, alternative="less",
    )
    expected = stats.ttest_ind([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], equal_var=True, alternative="less")
    assert result.equal_var
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.confidence_interval[0] == -math.inf
    assert result.confidence_interval[1] == pytest.approx(
        result.mean_difference
        + stats.t.ppf(0.95, result.degrees_of_freedom) * result.standard_error
    )
    assert "Both use Pooled StDev =" in str(result)
    assert "95% upper bound for difference:" in str(result)
    assert "T-Test of difference = 0 (vs <):" in str(result)
    assert (
        "There is insufficient evidence to conclude that the population mean "
        "of Data is less than that of Data 2."
    ) in str(result)


def test_two_sample_t_test_supports_one_constant_group():
    result = Analysis([1, 1, 1]).two_sample_t_test([1, 2, 3])
    assert math.isfinite(result.statistic)
    assert math.isfinite(result.p_value)


@pytest.mark.parametrize("first,second,kwargs", [
    ([1], [1, 2], {}),
    ([1, 2], [1], {}),
    ([1, 2], [1, float("nan")], {}),
    ([1, 1], [2, 2], {}),
    ([1, 2], [2, 3], {"alternative": "invalid"}),
    ([1, 2], [2, 3], {"confidence_level": 1}),
    ([1, 2], [2, 3], {"equal_var": 1}),
    ([1, 2], [2, 3], {"name1": ""}),
    ([1, 2], [2, 3], {"name2": "A\nB"}),
])
def test_two_sample_t_test_rejects_invalid_input(first, second, kwargs):
    with pytest.raises(ValueError):
        Analysis(first).two_sample_t_test(second, **kwargs)


def test_paired_t_test_matches_scipy_and_formats_output():
    first_values = [10, 12, 15, 13, 16]
    second_values = [8, 11, 12, 12, 14]
    analysis = Analysis(first_values)
    result = analysis.paired_t_test(
        second_values, name1="Before", name2="After",
    )
    expected = stats.ttest_rel(first_values, second_values)
    expected_interval = expected.confidence_interval()
    assert isinstance(result, PairedTResult)
    assert result.n == 5
    assert result.mean_difference == pytest.approx(np.mean(np.subtract(first_values, second_values)))
    assert result.std_dev_difference == pytest.approx(np.std(np.subtract(first_values, second_values), ddof=1))
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.degrees_of_freedom == 4
    assert result.confidence_interval == pytest.approx(
        (expected_interval.low, expected_interval.high)
    )
    output = str(result)
    assert "Paired T-Test and CI: Before, After" in output
    assert "Paired T for Before - After" in output
    assert "Difference" in output
    assert "95% CI for mean difference:" in output


def test_paired_t_test_one_sided_confidence_interval():
    first_values = [10, 12, 15, 13, 16]
    second_values = [8, 11, 12, 12, 14]
    result = Analysis(first_values).paired_t_test(
        second_values, alternative="greater", confidence_level=0.90,
    )
    expected = stats.ttest_rel(first_values, second_values, alternative="greater")
    expected_interval = expected.confidence_interval(confidence_level=0.90)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.confidence_interval == pytest.approx(
        (expected_interval.low, expected_interval.high)
    )
    assert result.confidence_interval[1] == math.inf
    assert "90% lower bound for mean difference:" in str(result)
    assert "(vs >)" in str(result)


@pytest.mark.parametrize("first,second,kwargs", [
    ([1], [1], {}),
    ([1, 2], [1], {}),
    ([1, 2], [1, float("nan")], {}),
    ([1, 2, 3], [0, 1, 2], {}),
    ([1, 2, 3], [1, 2, 3], {}),
    ([1, 2], [0, 1], {"alternative": "invalid"}),
    ([1, 2], [0, 1], {"confidence_level": 1}),
    ([1, 2], [0, 1], {"name1": ""}),
    ([1, 2], [0, 1], {"name2": "A\nB"}),
])
def test_paired_t_test_rejects_invalid_input(first, second, kwargs):
    with pytest.raises(ValueError):
        Analysis(first).paired_t_test(second, **kwargs)


def test_one_way_anova_matches_scipy_and_formats_output():
    data = [1, 2, 3, 2, 3, 4, 5, 6, 7]
    groups = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
    result = Analysis(data).one_way_anova(
        groups, group_name="Machine", name="Measurement",
    )
    report = str(result)
    assert "Null hypothesis         All population means are equal" in report
    assert "Alternative hypothesis  At least one population mean differs" in report
    assert "Conclusion (with 95% confidence): There is sufficient evidence" in str(
        replace(result, p_value=0.01)
    )
    assert "Conclusion (with 95% confidence): There is insufficient evidence" in str(
        replace(result, p_value=0.1)
    )
    expected = stats.f_oneway([1, 2, 3], [2, 3, 4], [5, 6, 7])
    assert isinstance(result, OneWayAnovaResult)
    assert result.df_factor == 2
    assert result.df_error == 6
    assert result.df_total == 8
    assert result.f_statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.ss_total == pytest.approx(sum(
        (value - np.mean(data)) ** 2 for value in data
    ))
    assert [group.group for group in result.groups] == ["A", "B", "C"]
    assert "One-way ANOVA: Measurement by Machine" in str(result)
    assert "Source" in str(result)
    assert "R-Sq(adj)" in str(result)
    assert "Individual 95% CIs For Mean Based on Pooled StDev" in str(result)
    assert "Pooled StDev =" in str(result)


def test_one_way_anova_mean_interval_plot_uses_pooled_standard_deviation():
    data = [1, 2, 3, 2, 3, 4, 5, 6, 7]
    groups = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
    result = Analysis(data).one_way_anova(groups, name="Measurement")
    ax = result.mean_interval_plot()
    ax.figure.canvas.draw()

    positions = [tick.get_text() for tick in ax.get_yticklabels()]
    assert positions == ["A", "B", "C"]
    assert ax.get_title() == "Individual 95% CIs For Mean Based on Pooled StDev"
    np.testing.assert_allclose(
        np.asarray(ax.lines[0].get_xdata(), dtype=float), [2, 3, 6]
    )
    expected_margin = stats.t.ppf(0.975, result.df_error) * np.sqrt(result.ms_error / 3)
    segments = ax.collections[0].get_segments()
    for segment, mean in zip(segments, [2, 3, 6]):
        assert segment[:, 0] == pytest.approx(
            [mean - expected_margin, mean + expected_margin]
        )
    plt.close(ax.figure)


def test_one_way_anova_supports_single_observation_group():
    result = Analysis([1, 2, 3, 4]).one_way_anova(["A", "B", "B", "B"])
    assert result.groups[0].std_dev is None
    assert result.groups[0].standard_error is None
    assert "A      1  1.00      *" in str(result)


@pytest.mark.parametrize("data,groups,kwargs", [
    ([1, 2], ["A"], {}),
    ([1, 2], ["A", "A"], {}),
    ([1, 2], ["A", "B"], {}),
    ([1, 1, 1, 1], ["A", "A", "B", "B"], {}),
    ([1, 2, 3], ["A", None, "B"], {}),
    ([1, 2, 3], ["A", "B", "B"], {"group_name": ""}),
    ([1, 2, 3], ["A", "B", "B"], {"name": "a\nb"}),
    ([1, 2, 3], ["A", "B", "B"], {"significance_level": 0}),
    ([1, 2, 3], ["A", "B", "B"], {"significance_level": 1}),
])
def test_one_way_anova_rejects_invalid_input(data, groups, kwargs):
    with pytest.raises(ValueError):
        Analysis(data).one_way_anova(groups, **kwargs)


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


def test_sigma_level_from_dpo_or_counts():
    from_dpo = sigma_level(dpo=0.02275)
    from_counts = sigma_level(defects=91, opportunities_per_unit=4, units=1000)
    assert from_counts == from_dpo
    assert from_dpo.dpmo == pytest.approx(22750)
    assert from_dpo.z_lt == pytest.approx(2, abs=1e-4)
    assert from_dpo.z_st == pytest.approx(3.5, abs=1e-4)
    assert sigma_level(3.4e-6).z_lt == pytest.approx(4.5, abs=0.002)
    assert sigma_level(3.4e-6).z_st == pytest.approx(6.0, abs=0.002)
    result = sigma_level(defects=125, units=2000, opportunities_per_unit=5)
    assert result.dpo == pytest.approx(0.0125)
    assert result.dpmo == pytest.approx(12500)
    assert result.z_lt == pytest.approx(2.241403, abs=1e-6)
    assert result.z_st == pytest.approx(3.741403, abs=1e-6)


def test_sigma_level_zero_and_full_defects():
    assert sigma_level(0).z_lt == math.inf
    assert sigma_level(0).z_st == math.inf
    assert sigma_level(1).z_lt == -math.inf
    assert sigma_level(1).z_st == -math.inf


@pytest.mark.parametrize("kwargs", [
    {},
    {"dpo": -0.01},
    {"dpo": 1.01},
    {"dpo": float("nan")},
    {"dpo": float("inf")},
    {"dpo": True},
    {"dpo": 0.1, "defects": 1, "opportunities_per_unit": 1, "units": 10},
    {"defects": 1, "opportunities_per_unit": 1},
    {"defects": 11, "opportunities_per_unit": 1, "units": 10},
    {"defects": -1, "opportunities_per_unit": 1, "units": 10},
    {"defects": 1, "opportunities_per_unit": 0, "units": 10},
    {"defects": 1, "opportunities_per_unit": 1, "units": 0},
    {"defects": 1.5, "opportunities_per_unit": 1, "units": 10},
])
def test_sigma_level_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        sigma_level(**kwargs)


def test_descriptive_and_capability():
    analysis = Analysis(DATA)
    result = analysis.descriptive_statistics()
    assert result.n == 10
    assert result.mean == pytest.approx(14)
    assert result.std_dev == pytest.approx(np.std(DATA, ddof=1))
    assert result.q1 == pytest.approx(np.percentile(DATA, 25))
    cap = analysis.capability(10, 20)
    within = np.mean(np.abs(np.diff(DATA))) / 1.128
    assert cap.cp == pytest.approx(10 / (6 * within))
    assert cap.cpk == pytest.approx(4 / (3 * within))
    assert cap.pp == pytest.approx(10 / (6 * result.std_dev))
    assert cap.ppk == pytest.approx(4 / (3 * result.std_dev))


def test_normal_capability_two_limits_and_ppm():
    result = Analysis([1, 2, 3, 4, 5]).capability(lsl=2, usl=4)
    assert result.std_within == pytest.approx(1 / 1.128)
    assert result.std_overall == pytest.approx(math.sqrt(2.5))
    assert result.cp == pytest.approx(0.376)
    assert result.cpk == pytest.approx(0.376)
    assert result.pp == pytest.approx(0.2108185107)
    assert result.ppk == pytest.approx(0.2108185107)
    assert result.observed.ppm_below_lsl == 200000
    assert result.observed.ppm_above_usl == 200000
    assert result.observed.ppm_total == 400000
    assert result.expected_within.ppm_total == pytest.approx(259319.9191)
    assert result.expected_overall.ppm_total == pytest.approx(527089.2569)


def test_normal_capability_one_limit_and_figure():
    analysis = Analysis([1, 2, 3, 4, 5])
    upper = analysis.capability(usl=2)
    assert upper.cp is None and upper.pp is None
    assert upper.cpl is None and upper.ppl is None
    assert upper.cpk == upper.cpu
    assert upper.ppk == upper.ppu
    assert upper.cpk < 0
    assert upper.observed.ppm_total == 600000
    assert upper.observed.ppm_below_lsl is None
    lower = analysis.capability(lsl=4)
    assert lower.cpk == lower.cpl
    assert lower.ppk == lower.ppl
    assert lower.observed.ppm_total == 600000
    assert lower.observed.ppm_above_usl is None
    figure = analysis.capability_analysis_normal(usl=2, name="Time")
    figure.canvas.draw()
    assert len(figure.axes) == 6
    assert figure.axes[1].get_xlabel() == "Time"
    assert figure._suptitle.get_text() == "Process Capability of Time"
    assert "N/A" in figure.axes[0].texts[0].get_text()
    assert "600000.00" in figure.axes[3].texts[0].get_text()
    plt.close(figure)


def test_normal_capability_histogram_bins():
    analysis = Analysis([1, 2, 3, 4, 5])
    figure = analysis.capability_analysis_normal(usl=4, bins=8)
    ax = figure.axes[1]
    assert len(ax.patches) == 8
    assert ax.patches[0].get_width() == pytest.approx(0.5)
    plt.close(figure)
    for bins in (0, -1, True):
        with pytest.raises(ValueError):
            analysis.capability_analysis_normal(usl=4, bins=bins)


def test_run_test_excludes_median_and_counts_runs():
    data = [1, 2, 3, 3, 4, 5, 1]
    result = Analysis(data).run_test()
    z, p = runstest_1samp([1, 2, 4, 5, 1], cutoff=3)
    assert (result.runs, result.n_below, result.n_above) == (3, 3, 2)
    assert (result.statistic, result.p_value) == pytest.approx((z, p))
    assert "Null hypothesis" in str(result) and "Alternative hypothesis" in str(result)
    assert "Conclusion (with 95% confidence)" in str(result)


def test_normality_tests():
    analysis = Analysis(DATA)
    shapiro = stats.shapiro(DATA)
    assert analysis.shapiro_test().p_value == pytest.approx(shapiro.pvalue)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        result = analysis.anderson_test()
    assert result.statistic == pytest.approx(0.23357648978269907)
    assert result.critical_values == pytest.approx((0.511, 0.575, 0.685, 0.795, 0.943))
    assert result.significance_levels == pytest.approx((15, 10, 5, 2.5, 1))


def test_normality_and_runs_reports_use_selected_significance():
    analysis = Analysis(DATA)
    runs = analysis.run_test(significance_level=0.1)
    shapiro = analysis.shapiro_test(significance_level=0.1)
    for result in (runs, shapiro):
        assert "Null hypothesis" in str(result) and "Alternative hypothesis" in str(result)
        assert "Conclusion (with 90% confidence): There is sufficient evidence" in str(replace(result, p_value=0.1))
        assert "Conclusion (with 90% confidence): There is insufficient evidence" in str(replace(result, p_value=0.2))
        assert "Conclusion (with 97.5% confidence)" in str(replace(result, significance_level=0.025))
    anderson = analysis.anderson_test(significance_level=0.1)
    critical = anderson.critical_values[anderson.significance_levels.index(10.0)]
    assert "Null hypothesis" in str(anderson) and "Alternative hypothesis" in str(anderson)
    assert "Conclusion (with 90% confidence): There is sufficient evidence" in str(replace(anderson, statistic=critical))
    assert "Conclusion (with 90% confidence): There is insufficient evidence" in str(replace(anderson, statistic=critical / 2))
    with pytest.raises(ValueError, match="Anderson-Darling significance_level"):
        analysis.anderson_test(significance_level=0.02)
    for method in (analysis.run_test, analysis.shapiro_test, analysis.anderson_test, analysis.normality_test):
        with pytest.raises(ValueError, match="significance_level"):
            method(significance_level=True)


def test_normality_plot_includes_hypotheses_and_conclusion():
    ax = Analysis(DATA).normality_test(significance_level=0.1)
    try:
        summary = ax.texts[0].get_text()
        assert "H0: normal distribution" in summary and "Ha: not normal" in summary
        assert "Alpha: 0.1" in summary and "Conclusion (with 90% confidence):" in summary
        assert ax.lines[1].get_label() == "Approx. 90% pointwise CI"
        z = ax.lines[1].get_ydata()
        fit = ax.lines[0].get_xdata()
        margin = stats.norm.isf(0.05) * np.std(DATA, ddof=1) * np.sqrt(
            1 / len(DATA) + z**2 / (2 * (len(DATA) - 1))
        )
        assert ax.lines[1].get_xdata() == pytest.approx(fit - margin)
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("data", [[], [1, float("nan")], [1, float("inf")], [[1, 2]]])
def test_invalid_data(data):
    with pytest.raises(ValueError):
        Analysis(data)


def test_undefined_and_invalid_analyses():
    constant = Analysis([1, 1, 1, 1, 1])
    assert math.isnan(constant.descriptive_statistics().skewness)
    for method in (constant.run_test, constant.shapiro_test, constant.anderson_test, constant.normality_test):
        with pytest.raises(ValueError):
            method()
    with pytest.raises(ValueError):
        constant.capability(0, 2)
    for limits in [(2, 2), (3, 2), (0, float("inf"))]:
        with pytest.raises(ValueError):
            Analysis(DATA).capability(*limits)
    with pytest.raises(ValueError):
        Analysis(DATA).capability()
    with pytest.raises(ValueError):
        Analysis([1, 2]).shapiro_test()
    with pytest.raises(ValueError):
        Analysis([1, 2, 3, 4]).anderson_test()


def test_plots_use_supplied_axes():
    analysis = Analysis(DATA)
    for method in (analysis.histogram, analysis.boxplot, analysis.run_chart, analysis.normality_test):
        fig, ax = plt.subplots()
        assert method(ax) is ax
        plt.close(fig)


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


def test_normality_test_coordinates_and_summary():
    analysis = Analysis(DATA)
    ax = analysis.normality_test()
    ordered = np.sort(DATA)
    quantiles = stats.norm.ppf((np.arange(1, 11) - 0.3) / 10.4)
    np.testing.assert_allclose(ax.collections[0].get_offsets(), np.column_stack((ordered, quantiles)))
    fit = ax.lines[0]
    assert fit.get_xdata() == pytest.approx(np.mean(DATA) + np.std(DATA, ddof=1) * fit.get_ydata())
    assert len(ax.lines) == 3
    statistic, p_value = normal_ad(np.asarray(DATA))
    summary = ax.texts[0].get_text()
    assert f"AD      {statistic:.4g}" in summary
    assert f"P-value {p_value:.4g}" in summary
    assert ax.get_ylabel() == "Percent"
    assert ax.get_title() == "Normal Probability Plot"
    plt.close(ax.figure)


def test_run_chart_statistics_example():
    data = [2, 5, 4, 3, 7, 9, 8, 1, 6]
    result = Analysis(data).run_chart_statistics()
    assert result.runs_about_median == 4
    assert result.expected_runs_about_median == pytest.approx(5.444444)
    assert result.longest_run_about_median == 4
    assert result.p_clustering == pytest.approx(0.1482, abs=0.0001)
    assert result.p_mixtures == pytest.approx(0.8518, abs=0.0001)
    assert result.runs_up_down == 5
    assert result.expected_runs_up_down == pytest.approx(5.666667)
    assert result.longest_run_up_down == 2
    assert result.p_trends == pytest.approx(0.2777, abs=0.0001)
    assert result.p_oscillation == pytest.approx(0.7223, abs=0.0001)


def test_run_chart_ties_and_degenerate_data():
    result = Analysis([1, 2, 2, 3]).run_chart_statistics()
    assert result.runs_about_median == 2
    assert result.longest_run_about_median == 3
    assert result.runs_up_down == 3
    ax = Analysis([1, 1, 1]).run_chart()
    assert "N/A" in ax.texts[0].get_text()
    assert "Ties" in ax.texts[2].get_text()
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    assert all(text.get_window_extent(renderer).y0 >= 0 for text in ax.texts)
    plt.close(ax.figure)
    result = Analysis([1]).run_chart_statistics()
    assert result.p_clustering is None
    assert result.p_trends is None


def test_normality_test_small_samples():
    ax = Analysis([1, 2]).normality_test()
    assert len(ax.lines) == 1
    assert "P-value" not in ax.texts[0].get_text()
    plt.close(ax.figure)
    ax = Analysis([1, 2, 3]).normality_test()
    assert len(ax.lines) == 3
    assert "P-value" not in ax.texts[0].get_text()
    plt.close(ax.figure)


def test_from_excel_and_chart_names(tmp_path):
    path = tmp_path / "input.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"Other": [0]}).to_excel(writer, sheet_name="Other", index=False)
        pd.DataFrame({"Value": [3, None, 1, 2]}).to_excel(writer, sheet_name="Data", index=False)
    analysis = Analysis.from_excel(path, column="Value", sheet_name="Data")
    ax = analysis.run_chart()
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [3, 1, 2])
    plt.close(ax.figure)
    ax = analysis.normality_test()
    np.testing.assert_array_equal(ax.collections[0].get_offsets()[:, 0], [1, 2, 3])
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="column"):
        Analysis.from_excel(path, column="Missing")
    with pytest.raises(ValueError, match="Worksheet"):
        Analysis.from_excel(path, column="Value", sheet_name="Missing")


def test_from_excel_rejects_non_numeric_cells(tmp_path):
    path = tmp_path / "input.xlsx"
    pd.DataFrame({"Value": [1, "bad", 3]}).to_excel(path, index=False)
    with pytest.raises(ValueError):
        Analysis.from_excel(path, column="Value")
