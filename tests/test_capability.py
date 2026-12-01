import math
import pickle

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from py6sigma import Analysis, CapabilityPerformance, CapabilityResult
from py6sigma._capability_normal import calculate_capability


def test_normal_capability_two_limits_and_ppm():
    result = Analysis([1, 2, 3, 4, 5]).capability(lsl=2, usl=4)
    assert result.std_within == pytest.approx(math.sqrt(math.pi) / 2, rel=1e-12)
    assert result.std_overall == pytest.approx(math.sqrt(2.5))
    assert result.cp == pytest.approx(0.37612638903183754)
    assert result.cpk == pytest.approx(0.37612638903183754)
    assert result.pp == pytest.approx(0.2108185107)
    assert result.ppk == pytest.approx(0.2108185107)
    assert result.observed.ppm_below_lsl == 200000
    assert result.observed.ppm_above_usl == 200000
    assert result.observed.ppm_total == 400000
    assert result.expected_within.ppm_total == pytest.approx(259159.82215792022)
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


def test_capability_facade_matches_feature_calculator_and_result_alias():
    data = np.asarray([1, 2, 3, 4, 5], dtype=float)
    expected = calculate_capability(data, 2, 4)
    actual = Analysis(iter(data)).capability(lsl=2, usl=4)
    assert actual == expected
    assert type(actual) is CapabilityResult
    assert type(actual.observed) is CapabilityPerformance
    assert CapabilityResult.__module__ == "py6sigma.analysis"
    assert CapabilityPerformance.__module__ == "py6sigma.analysis"


def test_capability_results_preserve_historical_pickle_bytes():
    result = Analysis([1, 2, 3, 4, 5]).capability(lsl=2, usl=4)
    performance = result.observed
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored_result = pickle.loads(pickle.dumps(result, protocol=protocol))
        restored_performance = pickle.loads(pickle.dumps(performance, protocol=protocol))
        assert pickle.dumps(restored_result, protocol=protocol) == pickle.dumps(result, protocol=protocol)
        assert pickle.dumps(restored_performance, protocol=protocol) == pickle.dumps(performance, protocol=protocol)
