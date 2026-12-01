import pickle

import pytest

import py6sigma
import py6sigma.analysis as legacy


@pytest.mark.parametrize("name", [
    "Analysis", "AndersonResult", "AnovaGroupResult", "CapabilityPerformance",
    "CapabilityResult", "DescriptiveResult", "OneSampleTResult",
    "OneVarianceResult", "OneWayAnovaResult", "PairedTResult", "TwoSampleTResult",
    "RunChartResult", "RunsResult", "ShapiroResult", "SigmaResult", "TestResult",
    "sigma_level",
])
def test_public_analysis_exports_preserve_legacy_object_identity(name):
    assert name in py6sigma.__all__
    assert getattr(py6sigma, name) is getattr(legacy, name)


@pytest.mark.parametrize("method,kwargs", [
    ("one_variance_test", {"hypothesized_std_dev": 2}),
    ("capability", {"lsl": 0, "usl": 10}),
])
def test_result_serialization_preserves_public_and_legacy_type(method, kwargs):
    result = getattr(py6sigma.Analysis(range(1, 9)), method)(**kwargs)
    restored = pickle.loads(pickle.dumps(result))
    name = type(result).__name__
    assert type(restored) is getattr(py6sigma, name)
    assert type(restored) is getattr(legacy, name)
    assert restored == result
