"""Statistical tools for Lean Six Sigma."""

from matplotlib.pyplot import show

from .analysis import Analysis, AndersonResult, AnovaGroupResult, CapabilityPerformance, CapabilityResult, DescriptiveResult, OneSampleTResult, OneVarianceResult, OneWayAnovaResult, PairedTResult, TwoSampleTResult, RunChartResult, RunsResult, ShapiroResult, SigmaResult, TestResult, sigma_level
from ._two_variance import TwoVarianceResult, VarianceRatioMethod
from ._equal_variances import EqualVarianceGroup, EqualVarianceTest, EqualVariancesResult
from ._one_sample_sign import OneSampleSignResult, SignConfidenceInterval
from ._mann_whitney import MannWhitneyResult
from ._moods_median import MoodMedianGroup, MoodMedianResult
from ._kruskal_wallis import KruskalWallisGroup, KruskalWallisResult
from ._correlation import CorrelationPair, CorrelationResult
from ._regression import LackOfFitResult, LinearRegressionResult, RegressionCoefficient
from ._chi_square import ChiSquareMethod, ChiSquareResult, chi_square_test
from ._one_proportion import OneProportionResult, one_proportion_test
from ._two_proportion import TwoProportionResult, two_proportion_test
from ._control_charts import (
    ControlChartPanel, ControlChartResult, ControlChartTestResult, i_mr_chart, xbar_r_chart, xbar_s_chart,
)
from ._attribute_charts import AttributeControlChartResult, c_chart, np_chart, p_chart, u_chart
from ._anom import AnomGroupResult, OneWayAnomResult, one_way_anom
from ._box_cox import BoxCoxCandidate, BoxCoxExplorationResult, BoxCoxResult, box_cox, box_cox_explore
from ._stem_leaf import StemLeafResult, StemLeafRow, stem_leaf_plot
from .pareto import pareto_chart
from .method_selection import (
    MethodCandidate, MethodSelection, control_chart_choice, select_control_chart,
    select_statistical_method, xy_table_choice,
)
from .scatter import scatter_plot
from .interval_plot import interval_plot

__all__ = [
    "Analysis",
    "AttributeControlChartResult",
    "AndersonResult",
    "AnovaGroupResult",
    "AnomGroupResult",
    "CapabilityPerformance",
    "CapabilityResult",
    "BoxCoxResult",
    "BoxCoxCandidate",
    "BoxCoxExplorationResult",
    "ChiSquareMethod",
    "ChiSquareResult",
    "ControlChartPanel",
    "ControlChartResult",
    "ControlChartTestResult",
    "DescriptiveResult",
    "CorrelationPair",
    "CorrelationResult",
    "EqualVarianceGroup",
    "EqualVarianceTest",
    "EqualVariancesResult",
    "LackOfFitResult",
    "LinearRegressionResult",
    "KruskalWallisGroup",
    "KruskalWallisResult",
    "MannWhitneyResult",
    "MoodMedianGroup",
    "MoodMedianResult",
    "OneSampleTResult",
    "OneProportionResult",
    "OneSampleSignResult",
    "OneVarianceResult",
    "OneWayAnovaResult",
    "OneWayAnomResult",
    "PairedTResult",
    "TwoSampleTResult",
    "TwoProportionResult",
    "TwoVarianceResult",
    "VarianceRatioMethod",
    "MethodCandidate",
    "MethodSelection",
    "RunChartResult",
    "RegressionCoefficient",
    "RunsResult",
    "ShapiroResult",
    "SigmaResult",
    "SignConfidenceInterval",
    "StemLeafResult",
    "StemLeafRow",
    "TestResult",
    "pareto_chart",
    "box_cox",
    "box_cox_explore",
    "stem_leaf_plot",
    "chi_square_test",
    "one_proportion_test",
    "two_proportion_test",
    "one_way_anom",
    "i_mr_chart",
    "xbar_r_chart",
    "xbar_s_chart",
    "p_chart",
    "np_chart",
    "c_chart",
    "u_chart",
    "select_control_chart",
    "control_chart_choice",
    "scatter_plot",
    "interval_plot",
    "select_statistical_method",
    "xy_table_choice",
    "sigma_level",
    "show",
]
