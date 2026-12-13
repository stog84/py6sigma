# Statistical Method Selection Guide for AI Tools

This guide connects Six Sigma decision support to py6sigma's method-selection
API. Assist users with problem framing, analysis choices, interpretation and
process-improvement decisions, not only Python code.

The method-selection API suggests methods; it does not test data, verify
assumptions, or replace analysis of the study design. Do not invent missing
information.

## Required reading before starting

Before giving Six Sigma advice, selecting a method, coding a statistical
analysis or interpreting results, read these documents in order:

1. [SIX_SIGMA_FUNDAMENTALS_AI.md](SIX_SIGMA_FUNDAMENTALS_AI.md): domain context,
   DMAIC, variation, measurement systems and process-improvement objectives.
2. [PY6SIGMA_DECISION_RULES_AI.md](PY6SIGMA_DECISION_RULES_AI.md): decision
   criteria for selecting analyses from the objective, data and study design.
3. [PY6SIGMA_INTERPRETATION_RULES_AI.md](PY6SIGMA_INTERPRETATION_RULES_AI.md):
   interpretation, limitations, practical significance and recommendations.

Then use this guide and [README.md](README.md) to check actual API names,
supported methods and implementation limits. Distinguish a method that is
appropriate in principle from one implemented in py6sigma; explain unsupported
cases rather than inventing a function or a result. Verify assumptions from
the study and data, request missing information, and treat numerical thresholds
as context-dependent guidance rather than universal acceptance criteria.
The Python library does not automatically load these documents.

Descriptive Q1/Q3 use n+1 interpolation (`method="weibull"`), matching the
boxplot and Mood summaries; p10/p50/p90 keep their existing linear convention.
Run-chart up/down lengths count consecutive comparisons, excluding each run's
starting observation; equal adjacent values belong to downward runs.
These corrections intentionally change some earlier outputs without changing
the public signatures.

## Technical map for code changes

Keep `import py6sigma`, `Analysis(...)`, public result fields and legacy imports
from `py6sigma.analysis` compatible. Extract calculations one family at a time;
do not combine moving code with changing statistical formulas or defaults.

| Area | Implementation owner | Public entry points | Regression tests |
| --- | --- | --- | --- |
| Facade, descriptives, t-tests, ANOVA, normality and runs | [analysis.py](src/py6sigma/analysis.py) | `Analysis` methods, `sigma_level` | [test_analysis.py](tests/test_analysis.py) |
| Normal capability for individual observations | [_capability_normal.py](src/py6sigma/_capability_normal.py) | `Analysis.capability`, `Analysis.capability_analysis_normal` | [test_capability.py](tests/test_capability.py), related cross-family tests in [test_analysis.py](tests/test_analysis.py) |
| One variance | [_one_variance.py](src/py6sigma/_one_variance.py) | `Analysis.one_variance_test` | [test_one_variance.py](tests/test_one_variance.py), cross-family report checks in [test_analysis.py](tests/test_analysis.py) |
| Two/equal variances | [_two_variance.py](src/py6sigma/_two_variance.py), [_equal_variances.py](src/py6sigma/_equal_variances.py) | `Analysis.two_variance_test`, `Analysis.test_equal_variances` | [test_analysis.py](tests/test_analysis.py) |
| Sign, rank and median tests | [_one_sample_sign.py](src/py6sigma/_one_sample_sign.py), [_mann_whitney.py](src/py6sigma/_mann_whitney.py), [_moods_median.py](src/py6sigma/_moods_median.py), [_kruskal_wallis.py](src/py6sigma/_kruskal_wallis.py) | Corresponding `Analysis` methods | [test_analysis.py](tests/test_analysis.py), [test_kruskal_wallis.py](tests/test_kruskal_wallis.py) |
| Correlation and regression | [_correlation.py](src/py6sigma/_correlation.py), [_regression.py](src/py6sigma/_regression.py) | `Analysis.correlation_analysis`, `Analysis.linear_regression` | [test_analysis.py](tests/test_analysis.py) |
| Counts and proportions | [_chi_square.py](src/py6sigma/_chi_square.py), [_one_proportion.py](src/py6sigma/_one_proportion.py), [_two_proportion.py](src/py6sigma/_two_proportion.py) | Standalone functions and `Analysis` adapters | [test_analysis.py](tests/test_analysis.py) |
| Control charts | [_control_charts.py](src/py6sigma/_control_charts.py), [_attribute_charts.py](src/py6sigma/_attribute_charts.py) | `i_mr_chart`, `xbar_r_chart`, `xbar_s_chart`, `p_chart`, `np_chart`, `c_chart`, `u_chart` and adapters | [test_control_charts.py](tests/test_control_charts.py) |
| Box-Cox transformation | [_box_cox.py](src/py6sigma/_box_cox.py) | `box_cox`, `Analysis.box_cox`, `box_cox_explore`, `Analysis.box_cox_explore` | [test_box_cox.py](tests/test_box_cox.py) |
| Stem-and-leaf plot | [_stem_leaf.py](src/py6sigma/_stem_leaf.py) | `stem_leaf_plot`, `Analysis.stem_leaf_plot` | [test_stem_leaf.py](tests/test_stem_leaf.py) |
| Mean interval plot | [interval_plot.py](src/py6sigma/interval_plot.py) | `interval_plot`, `Analysis.interval_plot` | [test_interval_plot.py](tests/test_interval_plot.py) |
| One-way analysis of means | [_anom.py](src/py6sigma/_anom.py) | `one_way_anom`, `Analysis.one_way_anom` | [test_anom.py](tests/test_anom.py) |
| Boxplots, Pareto and scatter plots | [analysis.py](src/py6sigma/analysis.py), [pareto.py](src/py6sigma/pareto.py), [scatter.py](src/py6sigma/scatter.py) | `Analysis.boxplot`, `pareto_chart`, `scatter_plot` | [test_plots.py](tests/test_plots.py) |
| Shared grouping | [_grouping.py](src/py6sigma/_grouping.py) | Internal grouping for analyses and plots | [test_analysis.py](tests/test_analysis.py), [test_plots.py](tests/test_plots.py) |
| Shared chart rendering and baseline checks | [_chart_common.py](src/py6sigma/_chart_common.py) | Internal helpers for variable and attribute charts | [test_control_charts.py](tests/test_control_charts.py) |
| Method selection | [method_selection.py](src/py6sigma/method_selection.py) | Selection and choice functions | [test_method_selection.py](tests/test_method_selection.py) |
| Exports and command line | [__init__.py](src/py6sigma/__init__.py), [cli.py](src/py6sigma/cli.py), [__main__.py](src/py6sigma/__main__.py) | Public exports, `python -m py6sigma`, `py6sigma` command | [test_public_api.py](tests/test_public_api.py), [test_cli.py](tests/test_cli.py) |
| Distribution privacy | [MANIFEST.in](MANIFEST.in), [check_distribution.py](tools/check_distribution.py) | Developer build check | [test_distribution.py](tests/test_distribution.py) |

Analyses and scatter plots import `_group_indices` from `_grouping.py`.
Both chart families import plotting, name validation and baseline-warning helpers
directly from `_chart_common.py`. Historical helper imports from `analysis.py`
and `_control_charts.py` remain aliases of the same functions, not wrappers.
Individual capability still shares its size-two range constant with control
charts; preserve this consistency. Reuse
[_hypothesis.py](src/py6sigma/_hypothesis.py) for common test-report wording.

One-variance input validation stays in the facade, in its existing order.
The internal calculator consumes the validated array and resolved name; it is
not a new public input-validation API. `OneVarianceResult` is defined in
`_one_variance.py` and re-exported unchanged through the facade and package.
Its historical `py6sigma.analysis` module metadata is retained for serialized
class references. Variance report labels still reuse `_display_variance_method`
from `_two_variance.py`.

Normal capability retains the individual-observation contract: within sigma
uses the average moving range and the shared exact size-two `d2` constant.
`CapabilityResult` and `CapabilityPerformance` are defined in
`_capability_normal.py`, re-exported by `analysis.py`, and retain their legacy
`py6sigma.analysis` module metadata for serialized references. The facade
validates and delegates; the feature module owns the calculations and normal
capability plot. This extraction does not add subgroup or non-normal capability.

### Development checks

Install development dependencies with `python -m pip install -e ".[test,dev]"`.
Then run:

```text
python -m ruff check src tests tools
python -m mypy
python -m pytest -q
python -m build
python -m tools.check_distribution dist
```

Set `MPLBACKEND=Agg` in the shell for headless tests.
[CI](.github/workflows/ci.yml) runs these checks on Windows and Linux with
Python 3.10 and 3.13, using a non-editable installation of the package.
Ruff currently checks syntax and selected correctness errors, not formatting.
Strict mypy initially covers the distribution checker only; expand its explicit
file list as typed feature modules are extracted. This is not a claim that the
whole statistical package has passed static type checking.

Private `benchmarks/`, `docs/` and `examples/` must stay untracked and absent
from source and wheel distributions. The build checker examines archives without
extracting them and fails if either format is missing or private paths appear.
The private external-validation suite is run separately where its fixtures exist;
public CI never downloads or publishes those references.

### Feature-change checklist

1. Locate the owner above, its actual callers and relevant tests.
2. Preserve facade signatures, exports, class identity and result/report contracts.
3. Keep changes local; use existing shared helpers before adding abstractions.
4. Add focused behavioral tests, including reports/plots when affected.
5. Run targeted checks, then the full suite at extraction milestones; re-run the
   private numerical references when available without changing their targets
   or tolerances merely to make a refactor pass.
6. Update this map if ownership changes and document intentional API changes.

Box-Cox transforms positive observations with `x**lambda` (or `log(x)` at
zero); omitted lambda minimizes standardized within-process variation over
[-5, 5]. Individual data use adjacent moving ranges; equal-sized consecutive
subgroups use bias-corrected pooled variation. Estimated lambda within `1e-8`
of zero is set to zero; otherwise it is not rounded. It returns transformed
observations, not confidence limits or an automatic simple-power selection.
It does not automatically transform control charts or capability
analyses, assess process stability, or guarantee normality.
Separately, `box_cox_explore` compares Anderson-Darling diagnostics for the
original data and fixed powers 0.5, 0, -0.5, -1, 2, each applied to the
original data. It reports every candidate and proposes the first with nominal
p > alpha, or none; it does not estimate an optimal power. The transformed
p-values are exploratory and uncalibrated for selection on the same data.
Non-rejection does not establish normality. The tests assume independent
observations from one distribution; use appropriate methods for dependent,
grouped, or unstable data.

`stem_leaf_plot` returns a printable stem-and-leaf result with depths and
negative stems. A power-of-ten leaf unit may be specified; otherwise it is
selected from the range. `split` controls 1, 2 or 5 rows per stem. Digits
beyond the leaf are truncated toward zero. The median row shows its count,
including `(0)` if the numerical median falls in an empty row. Automatic
scaling, negative cases and split stems are not broadly externally validated;
grouping and trimmed-outlier rows are unsupported.

`interval_plot` produces two-sided t intervals for one mean or one grouping
factor; a mapping also accepts separate sample columns. The default uses
individual sample standard deviations; `pooled=True` uses a common pooled
estimate and residual degrees of freedom, and `bonferroni=True` adjusts for
simultaneous coverage. It returns Matplotlib axes. Verify independent
observations and approximate within-group normality; pooling also requires
common variance. Interval overlap is not a test of mean differences.

`one_way_anom` compares group means with the sample-size-weighted grand mean
under independent, approximately normal observations and common variance.
It is not a control chart or a pairwise comparison. Balanced designs with more
than two groups and alpha from 0.001 to 0.1 use randomized quasi-Monte Carlo
integration, with an estimated numerical uncertainty and explicit convergence
failure; other multi-group designs use a Sidak-type t approximation. The
balanced numerical method supports at most 30 groups and has limited external
validation.

## Terminology

- **Y**: the response variable being studied; its type depends on what it
  measures.
- **X**: an explanatory or grouping variable; it may be absent when comparing
  one sample with a value.
- **Continuous**: a quantitative measurement on a continuous scale, such as
  duration; values may be rounded in a data file.
- **Discrete**: a distinct value, such as a category, binary outcome, or count.
  A numeric count should not automatically be treated as a category; this guide
  covers only some situations.
- **Binary**: a variable with exactly two defined categories, such as conforming
  or nonconforming; required for the proportion tests in this guide.
- **Sample/group**: a sample or group being studied. Count groups according to
  the study design, not the observed categories of Y.
- **Paired**: observations linked by person or unit, such as before-and-after
  measurements on the same people. Samples from the same population are not
  necessarily paired.
- **Independent**: observations or groups with no relevant pairing or
  dependence; verify this assumption from the study design.
- **Mean / median**: measures of location. A nonparametric test does not
  necessarily test a mean or even a median.
- **Variance**: a measure of squared dispersion; equal variances do not mean
  equal means.
- **Normal/non-normal/unknown distribution**: an assessment of the relevant
  model, not a property inferred automatically. For a paired t-test, assess the
  differences; for group comparisons, assess distributions within each group.
  A non-significant normality test does not prove normality; sample size and
  outliers matter.
- **Estimand**: the population characteristic of interest (mean, median,
  proportion, variance, association, etc.).

## Usage

```python
import py6sigma

print(py6sigma.xy_table_choice())
selection = py6sigma.select_statistical_method(
    y_type="continuous",
    x_type="discrete",
    objective="compare",
    samples=2,
    paired=False,
    distribution="non-normal",
)
for candidate in selection.candidates:
    print(candidate.name, candidate.available, candidate.note)
print(selection.missing)
print(selection.warnings)
```

- `y_type` and `x_type`: `"continuous"` or `"discrete"`; `x_type=None` means
  that no X variable was provided.
- `objective`: `"compare"` for comparing continuous samples; `"variance"` for
  dispersion; `"correlation"` or `"regression"` for two continuous variables;
  `"association"` for two categorical variables; `"proportion"` for a binary
  proportion.
- `samples`: number of samples or groups, or `None` if unknown.
- `paired`: `True` for paired observations, `False` for independent
  observations, or `None` if unknown or not applicable to one sample.
- `distribution`: `"normal"`, `"non-normal"`, or `"unknown"`; specify this only
  based on the study and analysis of the relevant data.
- `binary`: `True` for a response with two categories, `False` otherwise, or
  `None` if unknown. Do not infer this from the word "discrete" alone.
- `candidates` contains `MethodCandidate` objects with `name`, `available`,
  and `note`. `available=True` means py6sigma implements the method; it does
  not validate assumptions. The currently implemented tests are
  `Analysis.one_sample_t_test` for a mean, `Analysis.one_sample_sign_test`
  for a median, `Analysis.one_variance_test` for one continuous population (Bonett; the
  Chi-Square method assumes normality), `Analysis.two_variance_test` for
  independent continuous samples (F, Bonett and Levene by default; Bonett and Levene
  with `normal=False`, or F only with `normal=True`),
  `Analysis.test_equal_variances` for two or more independent groups,
  `Analysis.mann_whitney_test` for independent samples,
  `Analysis.moods_median_test` for two or more independent groups,
  `Analysis.kruskal_wallis_test` for ranks in two or more independent groups,
  `Analysis.correlation_analysis` for paired variables (Pearson or Spearman),
  `chi_square_test` for association in a two-way table of independent counts,
  `one_proportion_test` or `Analysis.one_proportion_test` for a binary proportion,
  `two_proportion_test` or `Analysis.two_proportion_test` for two independent
  binary proportions,
  `Analysis.linear_regression` for a continuous response and one predictor
  (linear by default; `degree=2` or `degree=3` for polynomial models),
  `Analysis.two_sample_t_test` for
  independent samples,
  `Analysis.paired_t_test` for paired observations, and
  `Analysis.one_way_anova` for independent groups.
- `missing` lists information still needed. Do not present a definitive
  selection until that information is known.
- `warnings` lists restrictions and situations outside the guide's scope. An
  empty candidate list does not mean that no statistical method exists.

The table is an illustrative summary generated from the method-selection
guidance; it does not replace checking assumptions and warnings. Mann-Whitney
requires independent samples. For non-normal paired data, the tool suggests
tests on the differences, with caveats; it does not determine a method for
multiple paired measurements or paired variances. Rank tests do not
automatically answer questions about means. Interpreting Mann-Whitney or
Kruskal-Wallis or Mood's median test as a test of medians requires assumptions
about the distributions.

The one-proportion test accepts summarized event/trial counts, or raw binary
0/1 data through `Analysis` with an explicit event value. It uses adjusted
Blaker exact inference for the two-sided alternative and exact binomial
inference with a one-sided Clopper-Pearson limit for `"less"` or `"greater"`.
The null proportion is optional; without it the result has no p-value.
Inference requires independent Bernoulli trials with a common probability.
Wilson-score intervals are not implemented.

The two-proportion test uses separate estimates for the normal Z-test by
default; `pooled=True` is allowed only for a zero hypothesized difference.
The difference is p1 - p2; confidence bounds always use separate estimates
(Wald), without continuity correction or clipping. One-sided intervals have
an infinite unused endpoint. Fisher's exact test is included only for a zero
null difference and has a separate conclusion, not an associated confidence
interval. Its two-sided probability ordering includes equally probable
tables. Counts below five trigger a normal-approximation warning; zero
estimated standard errors make the affected Z-test or interval unavailable.
Samples and trials must be independent; this is not for paired observations
or defects per unit. Counts and raw binary inputs follow the one-proportion
conventions, with at most 2**53 combined trials.

`chi_square_test` takes a rectangular two-way table of nonnegative integer
counts with positive margins and at least two rows and columns; it does not
accept missing values, and the total is limited to 2**53. Pearson and
likelihood-ratio results have no Yates correction. The report warns if an
expected count is below 5, and p-values and conclusions are unavailable if
any expected count is below 1. Observations must be independent, categories
mutually exclusive, and there must be no structural zeros. This is not a
goodness-of-fit or paired-categorical test; failure to reject independence
is not proof of independence.

Mood's median test uses Pearson chi-square without continuity correction. It
counts ties below the pooled median by default (`ties="above"` is also
available), requires at least two observations in every group, and warns
when an expected count is below five. Its individual sign-based median
intervals show their achieved confidence, which can differ from the requested
level for small groups. It does not automatically switch tie policies or omit
small groups.

Correlation analysis tests each pair against zero with two-sided p-values.
It describes the sample coefficient as weak below 0.2 in absolute value,
positive or negative from 0.2 to below 0.8, and strong from 0.8, identifying
perfect or near-perfect values separately. These descriptive cutoffs are
rules of thumb and do not replace the significance test.
Pearson inference assumes independent pairs from a bivariate normal
population; Spearman uses ranks and a t approximation. Pairwise intervals
and p-values are not adjusted for multiple comparisons. Missing observations
are rejected, not removed; at least three nonconstant paired observations
are required. The report states when a confidence interval is unavailable.

Regression includes an intercept, coefficient tests and
intervals, model summary, ANOVA, optional lack-of-fit test, and four residual
plots. Inference requires independent normal errors with constant variance
and a suitable model. Quadratic and cubic fits contain all lower-order terms;
the overall F-test does not establish that higher-order terms are necessary.
Near-zero residual variation makes inference
unavailable; negative predicted R-Sq is displayed as zero in the report but
remains available unmodified in the result. It rejects missing observations.

Control charts are available separately from hypothesis-test selection:
`i_mr_chart`, `xbar_r_chart`, and `xbar_s_chart`, plus matching `Analysis`
methods. I-MR takes time-ordered individual values; subgroup functions take
equal-sized rows or flat values with `subgroup_size`, while the `Analysis`
subgroup methods require `subgroup_size`. I-MR sigma uses MRbar/d2(2).
Size-two range constants use exact d2(2)=2/sqrt(pi) and d3(2)=sqrt(2-4/pi);
individual capability shares the same d2(2). This replaces rounded constants
for I-MR and size-two Xbar-R, changing within sigma and derived limits/indices
slightly. Range constants for larger subgroup sizes remain tabulated.
Xbar-R and Xbar-S default to `sigma_method="pooled"` in both standalone and
Analysis APIs: Sp = sqrt(mean(subgroup sample variances)), corrected by
c4(m*(n-1)+1), for m equal-sized subgroups of size n. This correction is
always applied; no uncorrected pooled option. The R-chart center is then
d2(n)*sigma, not the observed mean range; limits use (d2 +/- 3*d3)*sigma,
with the lower truncated at zero. The S-chart center is c4(n)*sigma,
not the observed average subgroup StDev; its limits use
(c4(n) +/- 3*sqrt(1-c4(n)**2))*sigma, with the lower truncated at zero.
Points remain the observed subgroup means/ranges/sample StDevs.
Explicit `sigma_method="rbar"` selects Rbar/d2(n) for Xbar-R; `"sbar"` selects
Sbar/c4(n) for Xbar-S. These reproduce the previous defaults.
Omitting the option now uses pooled sigma and can change limits and signals;
I-MR does not take this option. Both subgroup charts share the corrected pooled estimator.
`estimation_method` and console output identify the estimator. Graphs label
Xbar, R and S centers with X-double-bar, R-bar and S-bar rather than CL.
Limits remain at 3 sigma. `tests` defaults to `(1,)` for
backward compatibility; pass `"all"` or a non-empty iterable of integers
1-8 to select additional tests. Selections are sorted and deduplicated.
I/Xbar panels support Tests 1-8; MR/R/S panels use only selected Tests 1-4.
No applicable dispersion tests produces an explicit not-assessed warning.
Standard rules: 1 -> outside 3 sigma; 2 -> 9 on one side; 3 -> 6 trending;
4 -> 14 alternating; 5 -> 2/3 beyond 2 sigma on one side; 6 -> 4/5 beyond
1 sigma on one side; 7 -> 15 within 1 sigma; 8 -> 8 beyond 1 sigma, either
side (both sides not required). Complete windows are required; signals mark
the current point, not the whole contributing run. For 5/6 that point must
be in the qualifying outer zone. Ties break trends and alternation;
center-line ties break side runs. Outer-zone tests are strict; Test 7
includes its boundaries. No custom rule lengths or thresholds.
Panel `test_results` contains `ControlChartTestResult` entries (`test`,
`description`, `out_of_control`); panel `out_of_control` is their union.
Console reports retain every test failure; plots label the lowest failed
test number per point. More tests increase false alarms.
Results are printable and expose both panels' points, limits and 1-based
signal indices. Plot separately with `result.plot()`. MR begins at observation
2. Xbar-R supports sizes 2-25; prefer Xbar-S above 8. Missing observations,
partial or unequal subgroups, and zero estimated variation raise errors.
Limits from fewer than 25 observations/subgroups are flagged as preliminary.
Interpret dispersion first. No signal does not prove control; control does
not imply capability. These charts have no hypothesis-test confidence-level
heading. Historical parameters, stages and transformations are not supported.

Attribute control charts: `p_chart(defectives, subgroup_sizes)`,
`np_chart(defectives, subgroup_sizes)`, `c_chart(defects)` and
`u_chart(defects, subgroup_sizes)`, also as matching `Analysis` methods.
Stored values are subgroup counts, not raw binary observations or rates.
P/NP use pooled sum(defectives)/sum(n); U uses sum(defects)/sum(exposure).
NP supports varying centers with varying sample sizes. C assumes equal
inspection exposure; U accepts positive, possibly fractional exposures.
Counts must be nonnegative integers (integral-valued floats accepted).
P/NP sizes must be positive integers, with count <= size. At least two
subgroups are required; totals for counts and sizes/exposures cannot exceed
2**53. Missing, mismatched and invalid inputs raise errors.
`AttributeControlChartResult` exposes points, centers and limits as tuples
per subgroup, pooled `estimate`, counts, sizes, warnings and 1-based signals.
Reports print subgroup-specific limits; `.plot()` returns one panel with
stepped limits when needed. Lower limits are clipped at zero, P upper
limits at 1 and NP upper limits at n. Only 3-sigma Test 1 is implemented.
Zero/all-defective baselines are allowed with a collapsed-limit warning.
Fewer than 25 subgroups and expected counts below 5 also produce warnings;
these are rules of thumb, not assumption checks.
Verify independent binomial trials or Poisson defects with consistent
exposure units. No automatic dispersion diagnostics or Laney corrections.

`control_chart_choice()` prints a chart-selection overview;
`select_control_chart()` returns `MethodSelection` separately from
hypothesis-test selection. Specify `data_type="continuous"` with
`subgroup_size`: 1 -> I-MR, 2-8 -> Xbar-R, 9+ -> Xbar-S. Unequal continuous
subgroups (`constant_size=False`) are unavailable. For
`data_type="attribute"`, specify `attribute_type="defectives"` or `"defects"`
and `constant_size` (equal numbers inspected or equal inspection exposure).
Defectives: constant -> NP/P, varying -> P (NP remains callable).
Defects: constant -> C/U, varying -> U. Missing metadata is returned in
`missing`; never infer count semantics or model validity from the values.
Availability does not establish suitability; over/underdispersion may need
unimplemented Laney P'/U' charts.

Methods for ordinal data, paired proportions, mixed models, and
complex designs are not selected automatically. Small counts, outliers,
dependence, and multiple comparisons may require other methods. Association
does not establish causation.
