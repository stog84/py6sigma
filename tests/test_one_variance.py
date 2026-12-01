import math
import pickle
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from py6sigma import Analysis, OneVarianceResult
from py6sigma._one_variance import OneVarianceResult as FeatureOneVarianceResult, calculate_one_variance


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


@pytest.mark.parametrize("data,alternative,confidence_level", [
    ([1, 2, 3, 4, 5], "two-sided", 0.95),
    ([1, 2], "less", 0.99),
    ([1, 2, 3, 4, 5], "greater", 0.9),
])
def test_one_variance_facade_matches_feature_calculator(data, alternative, confidence_level):
    expected = calculate_one_variance(
        np.asarray(data, dtype=float), 1.5, alternative=alternative,
        confidence_level=confidence_level, name="Measurement",
    )
    actual = Analysis(iter(data)).one_variance_test(
        1.5, alternative=alternative, confidence_level=confidence_level, name="Measurement",
    )
    assert actual == expected
    assert str(actual) == str(expected)
    assert type(actual) is OneVarianceResult is FeatureOneVarianceResult


def test_one_variance_facade_preserves_loaded_column_name_and_override(tmp_path):
    path = tmp_path / "measurements.xlsx"
    pd.DataFrame({"Length": [1, 2, 3, 4, 5]}).to_excel(path, index=False)
    analysis = Analysis.from_excel(path, "Length")
    assert analysis.one_variance_test(1.5).name == "Length"
    assert analysis.one_variance_test(1.5, name="Beam").name == "Beam"


def test_one_variance_result_preserves_historical_pickle_reference():
    result = Analysis([1, 2, 3, 4, 5]).one_variance_test(1.5)
    serialized = pickle.dumps(result, protocol=0)
    assert b"cpy6sigma.analysis\nOneVarianceResult\n" in serialized
    restored = pickle.loads(serialized)
    assert type(restored) is OneVarianceResult
    assert restored == result
