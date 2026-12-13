import numpy as np
import pytest

import py6sigma
import py6sigma._box_cox as box_cox_module


@pytest.mark.parametrize(
    "power, expected",
    [
        (1, [1, 4, 9]),
        (0.5, [1, 2, 3]),
        (0, np.log([1, 4, 9])),
        (-1, [1, 0.25, 1 / 9]),
    ],
)
def test_specified_transformation(power, expected):
    result = py6sigma.box_cox([1, 4, 9], lambda_value=power)
    assert result.transformed == pytest.approx(expected)
    assert result.lambda_value == power
    assert not result.estimated
    assert result.standardized_stdev is None


def test_individual_lambda_uses_moving_ranges_and_respects_order():
    data = [1, 2, 4, 8]
    result = py6sigma.Analysis(data).box_cox()
    assert result.estimated
    assert result.lambda_value == 0
    assert result.transformed == pytest.approx(np.log(data))
    assert result.standardized_stdev == pytest.approx(
        np.exp(np.mean(np.log(data))) * np.log(2) * np.sqrt(np.pi) / 2
    )
    reordered = py6sigma.box_cox([1, 2, 8, 4])
    assert abs(reordered.lambda_value) > 0.1


def test_near_zero_estimated_lambda_uses_log_transform(monkeypatch):
    def near_zero_minimum(objective, **kwargs):
        class Result:
            success = True
            x = 1.4501348137233684e-8
            fun = objective(x)

        return Result()

    monkeypatch.setattr(box_cox_module, "minimize_scalar", near_zero_minimum)
    result = py6sigma.box_cox([1, 2, 4, 8])
    assert result.lambda_value == 0
    assert result.transformed == pytest.approx(np.log([1, 2, 4, 8]))


def test_subgroup_lambda_uses_within_not_overall_variation():
    data = [1, 2, 4, 2, 4, 8]
    result = py6sigma.box_cox(data, subgroup_size=3)
    assert result.lambda_value == 0
    assert result.subgroup_size == 3
    assert py6sigma.Analysis(data).box_cox(subgroup_size=3) == result
    expected_pooled = np.log(2) * np.exp(np.mean(np.log(data)))
    c4_five = 3 * np.sqrt(np.pi / 2) / 4
    assert result.standardized_stdev == pytest.approx(expected_pooled / c4_five)


def test_lambda_search_includes_bounds():
    result = py6sigma.box_cox([1] * 99 + [2])
    assert result.lambda_value == -5


@pytest.mark.parametrize("data", [[], [1], [1, 0], [1, -1], [1, float("nan")]])
def test_invalid_observations(data):
    with pytest.raises(ValueError):
        py6sigma.box_cox(data)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_subgroup_size(size):
    with pytest.raises(ValueError, match="subgroup_size"):
        py6sigma.box_cox([1, 2, 3, 4], subgroup_size=size)


@pytest.mark.parametrize("power", [True, float("nan"), float("inf"), -5.1, 5.1])
def test_invalid_lambda(power):
    with pytest.raises(ValueError, match="lambda_value"):
        py6sigma.box_cox([1, 2], lambda_value=power)


def test_incomplete_or_zero_variation_subgroups():
    with pytest.raises(ValueError, match="subgroups"):
        py6sigma.box_cox([1, 2, 3], subgroup_size=2)
    with pytest.raises(ValueError, match="variation"):
        py6sigma.box_cox([1, 1, 2, 2], subgroup_size=2)
    with pytest.raises(ValueError, match="variation"):
        py6sigma.box_cox([2, 2, 2])
    assert py6sigma.box_cox([2, 2], lambda_value=1).transformed == pytest.approx([2, 2])


def test_unrepresentable_transformation_is_rejected():
    with pytest.raises(ValueError, match="cannot be represented"):
        py6sigma.box_cox([1e-300, 1e300], lambda_value=5)


def test_exploration_reports_all_candidates_and_proposes_first_passing_power():
    data = [1, 4, 9, 16, 25, 36, 49, 64]
    result = py6sigma.Analysis(data).box_cox_explore()
    assert result.original_statistic == pytest.approx(0.2684, abs=0.00005)
    assert result.original_p_value == pytest.approx(0.574, abs=0.0005)
    assert [candidate.transformation.lambda_value for candidate in result.candidates] == [
        0.5, 0, -0.5, -1, 2,
    ]
    assert result.proposed == result.candidates[0]
    assert result.proposed.transformation.transformed == pytest.approx(np.sqrt(data))
    assert result.proposed.statistic == pytest.approx(0.1340, abs=0.00005)
    assert result.proposed.p_value == pytest.approx(0.9615, abs=0.00005)
    report = str(result)
    assert "H0:" in report and "Ha:" in report and "Significance level = 0.05" in report
    assert "original normality test did not reject" in report
    assert "not calibrated for selection on the same data" in report
    assert "normality does not prove normality" in report


def test_exploration_uses_selected_significance_level_and_candidate_order():
    data = [1, 1.3, 1.7, 2.4, 3.8, 6, 9, 17, 25, 40]
    result = py6sigma.box_cox_explore(data, significance_level=0.2)
    assert result.candidates[0].p_value < 0.2
    assert result.candidates[1].p_value > 0.2
    assert result.proposed == result.candidates[1]
    assert result.proposed.transformation.transformed == pytest.approx(np.log(data))
    assert "Significance level = 0.2" in str(result)


def test_exploration_returns_no_proposal_when_all_candidates_reject():
    result = py6sigma.box_cox_explore([1] * 18 + [20] * 2)
    assert result.proposed is None
    assert len(result.candidates) == 5
    assert "No candidate" in str(result)


@pytest.mark.parametrize("data", [[1, 2, 3, 4], [1] * 5, [1, 2, 3, 4, 0]])
def test_exploration_rejects_invalid_data(data):
    with pytest.raises(ValueError):
        py6sigma.box_cox_explore(data)


@pytest.mark.parametrize("level", [0, 1, True, float("nan")])
def test_exploration_rejects_invalid_significance(level):
    with pytest.raises(ValueError, match="significance_level"):
        py6sigma.box_cox_explore([1, 2, 3, 4, 5], significance_level=level)
