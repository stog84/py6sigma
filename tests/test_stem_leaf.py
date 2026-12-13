import pytest

import py6sigma


def rows(result):
    return [(row.depth, row.stem, row.leaves) for row in result.rows]


def test_stems_gaps_and_median_depth():
    data = [44, 46, 47, 49, 63, 64, 66, 68, 72, 72, 75, 76, 81, 84, 88, 106]
    result = py6sigma.Analysis(data).stem_leaf_plot(name="Measurements")
    assert result.n == 16
    assert result.leaf_unit == 1
    assert rows(result) == [
        ("4", "4", "4679"), ("4", "5", ""), ("8", "6", "3468"),
        ("(4)", "7", "2256"), ("4", "8", "148"), ("1", "9", ""), ("1", "10", "6"),
    ]
    assert "Stem-and-leaf of Measurements  N = 16" in str(result)
    assert "Leaf Unit = 1" in str(result)
    assert py6sigma.stem_leaf_plot(data, name="Measurements") == result


def test_split_stems_and_negative_zero():
    result = py6sigma.stem_leaf_plot(
        [-1.9, -1.2, -0.9, -0.1, 0, 0.2, 0.9, 1.3], leaf_unit=0.1, split=2
    )
    assert rows(result) == [
        ("1", "-1", "9"), ("2", "-1", "2"), ("3", "-0", "9"),
        ("(1)", "-0", "1"), ("4", "0", "02"), ("2", "0", "9"), ("1", "1", "3"),
    ]


def test_truncation_and_median_in_an_empty_row():
    result = py6sigma.stem_leaf_plot([1.99, 21.01], leaf_unit=1)
    assert rows(result) == [("1", "0", "1"), ("(0)", "1", ""), ("1", "2", "1")]


def test_constant_data_and_five_way_split():
    assert rows(py6sigma.stem_leaf_plot([2, 2, 2], leaf_unit=1)) == [("(3)", "0", "222")]
    result = py6sigma.stem_leaf_plot([1, 2, 7, 8], leaf_unit=1, split=5)
    assert rows(result) == [
        ("1", "0", "1"), ("2", "0", "2"), ("(0)", "0", ""),
        ("2", "0", "7"), ("1", "0", "8"),
    ]


@pytest.mark.parametrize("data", [[], [[1, 2]], [1, float("nan")], [float("inf")]])
def test_invalid_data(data):
    with pytest.raises(ValueError):
        py6sigma.stem_leaf_plot(data)


@pytest.mark.parametrize("unit", [0, -1, 2, 0.3, True, float("inf")])
def test_invalid_leaf_unit(unit):
    with pytest.raises(ValueError, match="leaf_unit"):
        py6sigma.stem_leaf_plot([1, 2], leaf_unit=unit)


@pytest.mark.parametrize("split", [0, 3, 10, True, 2.5])
def test_invalid_split(split):
    with pytest.raises(ValueError, match="split"):
        py6sigma.stem_leaf_plot([1, 2], split=split)


def test_excessively_fine_leaf_unit_is_rejected():
    with pytest.raises(ValueError, match="500 rows"):
        py6sigma.stem_leaf_plot([1, 1000], leaf_unit=0.01)
