import numpy as np
import pytest
from scipy import stats

import py6sigma


@pytest.mark.parametrize("samples", [
    [[1, 3, 5, 7, 9], [2, 4, 6, 8, 10], [11, 12, 13, 14, 15]],
    [[1, 1, 2, 3, 4], [2, 2, 3, 5, 6, 7], [1, 3, 5, 5, 9]],
    [[1, 2, 3], [3, 4, 5, 6]],
])
def test_kruskal_wallis_matches_scipy_and_group_rank_calculations(samples):
    data = sum(samples, [])
    groups = [i for i, sample in enumerate(samples) for _ in sample]
    result = py6sigma.Analysis(data).kruskal_wallis_test(
        groups, name="Response", group_name="Factor", confidence_level=0.9
    )
    expected = stats.kruskal(*samples)
    assert isinstance(result, py6sigma.KruskalWallisResult)
    assert result.statistic == pytest.approx(expected.statistic, abs=1e-12)
    assert result.p_value == pytest.approx(expected.pvalue, abs=1e-12)
    assert result.degrees_of_freedom == len(samples) - 1
    assert result.overall_mean_rank == (len(data) + 1) / 2
    assert result.statistic_unadjusted == pytest.approx(result.statistic * result.tie_correction)
    ranks = stats.rankdata(data)
    offset = 0
    for label, (summary, sample) in enumerate(zip(result.groups, samples)):
        rank_mean = np.mean(ranks[offset:offset + len(sample)])
        z = (rank_mean - result.overall_mean_rank) / np.sqrt(
            (len(data) + 1) * (len(data) / len(sample) - 1) / 12
        )
        assert summary.group == label
        assert summary.n == len(sample)
        assert summary.median == np.median(sample)
        assert summary.mean_rank == pytest.approx(rank_mean)
        assert summary.z_value == pytest.approx(z)
        offset += len(sample)
    assert "Alpha = 0.1" in str(result)


def test_report_distinguishes_tie_adjusted_and_unadjusted_conclusions():
    samples = [[3, 1, 0, 2, 1, 0], [3, 3, 2, 2, 1, 2], [2, 0, 0, 1, 1, 0]]
    result = py6sigma.Analysis(sum(samples, [])).kruskal_wallis_test(
        ["A"] * 6 + ["B"] * 6 + ["C"] * 6
    )
    report = str(result)
    assert result.has_ties
    assert result.p_value_unadjusted > 0.05 > result.p_value
    assert "Null hypothesis (H0)" in report
    assert "Alternative hypothesis (Ha)" in report
    assert "Alpha = 0.05" in report
    assert "Conclusions (with 95% confidence)" in report
    assert "Not adjusted for ties: There is insufficient evidence" in report
    assert "Adjusted for ties: There is sufficient evidence" in report
    assert "Independent groups; chi-square approximation." not in report
    assert "Interpretation as a difference in medians" not in report
    assert "A non-significant result does not establish equality" not in report


def test_no_ties_and_small_group_warning():
    result = py6sigma.Analysis([1, 2, 3, 4]).kruskal_wallis_test(["A", "B", "B", "B"])
    assert not result.has_ties
    assert result.tie_correction == 1
    assert "fewer than 5 observations" in str(result)
    assert "Adjusted for ties" not in str(result)
    assert "A non-significant result does not establish equality" not in str(result)


def test_report_sorts_numeric_groups_and_formats_compact_table():
    result = py6sigma.Analysis([1, 2, 4, 5, 6, 8]).kruskal_wallis_test(
        [10, 10, 2, 2, 3, 3], name="Response", group_name="Group"
    )
    assert [group.group for group in result.groups] == [10, 2, 3]
    lines = str(result).splitlines()
    header = next(i for i, line in enumerate(lines) if "Ave Rank" in line)
    assert [line.split()[0] for line in lines[header + 1:header + 5]] == ["2", "3", "10", "Overall"]
    assert lines[header + 1].split()[2:] == ["4.50", "3.5", "0.00"]
    assert f"H = {result.statistic:.2f}  DF = 2  P = {result.p_value:.3f}" in str(result)


def test_report_sorts_mixed_group_labels_and_preserves_small_medians():
    result = py6sigma.Analysis([1e-300, 2e-300, 3e-300, 4e-300]).kruskal_wallis_test(
        ["A", "A", 2, 2]
    )
    lines = str(result).splitlines()
    header = next(i for i, line in enumerate(lines) if "Ave Rank" in line)
    assert [line.split()[0] for line in lines[header + 1:header + 3]] == ["2", "A"]
    assert all(float(line.split()[2]) > 0 for line in lines[header + 1:header + 3])


@pytest.mark.parametrize(("data", "groups", "kwargs"), [
    ([1, 2, 3], ["A", "A"], {}),
    ([1, 2, 3], ["A", "A", "A"], {}),
    ([1, 1, 1], ["A", "A", "B"], {}),
    ([1, 2, 3], ["A", "A", None], {}),
    ([1, 2, 3], ["A", "A", "B"], {"confidence_level": 0}),
    ([1, 2, 3], ["A", "A", "B"], {"confidence_level": True}),
    ([1, 2, 3], ["A", "A", "B"], {"name": ""}),
    ([1, 2, 3], ["A", "A", "B"], {"group_name": "\n"}),
])
def test_invalid_kruskal_wallis_inputs(data, groups, kwargs):
    with pytest.raises(ValueError):
        py6sigma.Analysis(data).kruskal_wallis_test(groups, **kwargs)
