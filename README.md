# py6sigma

Open-source Python tools for Lean Six Sigma statistical analysis. This first
release includes descriptive statistics, run and normality tests, capability
analysis, t-tests, one-way ANOVA, and control charts.

## Validation & Numerical Reliability

Numerical correctness is a primary design goal of Py6Sigma.

Py6Sigma includes an automated external-validation benchmark suite built from
published statistical references, worked examples and independently verified
numerical results.

Current validation baseline:

- 34 executable reference cases
- 401 numerical output checks
- 401 / 401 checks accepted
- 40 full-precision reference values validated
- 684 regression tests passing

The validation suite currently covers a growing subset of:

- Descriptive statistics
- Hypothesis testing
- ANOVA
- Correlation analysis
- Regression
- Normality analysis
- Process capability
- Run charts
- I-MR charts
- Xbar-R charts
- Xbar-S charts
- Attribute control charts

Reference datasets, expected values and numerical tolerances are frozen and
executed automatically as regression tests.

The benchmark suite is designed to detect numerical regressions, validate
statistical calculations and support long-term maintainability of the project.

### Scope

A passing benchmark does not imply complete coverage of all statistical
methods implemented by Py6Sigma.

Coverage status, validated calculation families and remaining validation gaps
are documented separately and tracked explicitly.

Py6Sigma favors transparent validation, reproducible benchmarks and
independently verifiable numerical results.

## AI-assisted Six Sigma support

AI assistants working with py6sigma should help users frame process-improvement
problems, choose appropriate analyses, interpret results and make evidence-based
decisions, in addition to writing Python code.

Before recommending a statistical method, coding an analysis or interpreting
results, read these project guides in order:

1. [Six Sigma fundamentals](SIX_SIGMA_FUNDAMENTALS_AI.md): process thinking,
   DMAIC, variation, measurement quality and improvement objectives.
2. [Analysis decision rules](PY6SIGMA_DECISION_RULES_AI.md): information to
   establish and criteria for choosing tests, capability studies and control charts.
3. [Result interpretation rules](PY6SIGMA_INTERPRETATION_RULES_AI.md):
   conclusions, limitations, practical significance and operational recommendations.

Then consult the [AI method-selection and API guide](README_AI.md) and the
usage sections below for implemented functions and their limitations. Establish
the user's objective and study design, request missing information, and verify
assumptions rather than inventing them. Numerical thresholds require context;
the guides do not automatically validate data or establish method suitability.
These documents provide context for AI-assisted conversations; importing
`py6sigma` does not automatically load them.

## Installation

Python 3.10 or later is required:

```shell
python -m pip install .
```

## Usage

To see the library description, its capabilities, and the CSV command options:

```shell
python -m py6sigma --help
```

The Python API provides more functionality than the CSV command:

```python
import py6sigma

analysis = py6sigma.Analysis([12, 13, 11, 15, 18, 14, 16, 11, 13, 17])
print(analysis.descriptive_statistics())
print(analysis.run_test())
print(analysis.shapiro_test())
print(analysis.anderson_test())
print(analysis.one_sample_t_test(hypothesized_mean=15))
print(analysis.capability(lsl=10, usl=20))
analysis.capability_analysis_normal(lsl=10, usl=20)
analysis.normality_test()
analysis.run_chart()
print(analysis.run_chart_statistics())
py6sigma.show()
```

Hypothesis-test conclusion headings show the selected confidence level; the
decision still uses the corresponding significance level, `1 - confidence`.

### Box-Cox transformation

```python
result = py6sigma.box_cox([12, 13, 11, 15, 18, 14])
print(result)
print(result.lambda_value, result.transformed)

# Apply a specified power, or estimate from consecutive rational subgroups.
log_data = py6sigma.Analysis([12, 13, 11, 15]).box_cox(lambda_value=0)
grouped = py6sigma.box_cox([12, 13, 11, 15, 18, 14], subgroup_size=2)
```

Inputs must be finite and strictly positive. For a nonzero lambda, transformed
values are `x**lambda`; for zero, they are `log(x)`. In particular, negative
powers reverse the order of the observations. These values differ in scale
and offset from the conventional `(x**lambda - 1) / lambda` definition.
If lambda is omitted, the search is limited to [-5, 5] and minimizes the
within-process standard deviation of geometrically standardized transformed
values. Individual observations use adjacent moving ranges; consecutive,
complete, equal-sized subgroups use pooled within-subgroup variation.
An estimate within `1e-8` of zero is set to zero to avoid a numerical near-zero
power producing values near 1 instead of logarithms. Otherwise the estimated
lambda is not rounded. Confidence limits, automatic selection of simple powers,
and integration with capability analysis or control charts are not provided.
Fixed lambda can be applied to constant data; estimation requires positive
within-process variation.

For an exploratory before-and-after Anderson-Darling comparison:

```python
comparison = py6sigma.Analysis([12, 13, 11, 15, 18, 14]).box_cox_explore()
print(comparison)
if comparison.proposed is not None:
    transformed = comparison.proposed.transformation.transformed
    py6sigma.Analysis(transformed).normality_test()
```

`box_cox_explore` also works as a standalone function. It tests the original
data and each of the powers `0.5`, `0`, `-0.5`, `-1`, `2`, in that order,
each applied independently to the original observations. It proposes the
first candidate whose nominal p-value is greater than the selected
`significance_level` (0.05 by default), or returns no proposal. All candidates
are reported even after a proposal is found. This is a separate exploratory
selection rule, not the within-process optimization above. At least five
nonconstant observations are required.

The candidate p-values are not calibrated for choosing a transformation using
the same data and must not be used as confirmatory p-values. A non-significant
test does not establish normality; an independent validation sample may help.
These tests assume independent observations from one distribution; grouped,
serially dependent or unstable data require appropriate analysis.

Use time-ordered observations and rational subgroups, and investigate process
stability, outliers, and measurement quality before fitting a transformation.
Transformation does not guarantee normality or fix an unstable process. Assess
the transformed data and the assumptions of the intended analysis; transform
specification limits consistently and reverse their roles for negative powers.

### Stem-and-leaf plot

```python
result = py6sigma.Analysis([44, 46, 47, 49, 63, 64, 66, 68, 72, 75]).stem_leaf_plot()
print(result)

# Choose the leaf precision and divide each stem into two rows.
print(py6sigma.stem_leaf_plot([1.2, 1.8, 2.1, 2.7], leaf_unit=0.1, split=2))
```

The textual display includes sample size, leaf unit, cumulative depths, stems,
and ordered leaves. The depth in parentheses is the count in the row containing
the numerical median; if the median lies in an empty row, the depth is `(0)`.
Negative stems include `-0`, and their leaves are shown in decreasing order.
Digits beyond the leaf unit are truncated toward zero, so a displayed leaf is
an approximation when the input has additional precision. `leaf_unit` must be
a positive power of ten; `split` is 1, 2, or 5 rows per stem. By default the
unit is chosen from the data range and may differ from other software's
automatic scaling. More than 500 rows is rejected; choose a coarser unit.
Grouped plots and trimmed-outlier rows are not implemented.

### Numerical conventions and corrections

Descriptive Q1/Q3 use the n+1 interpolation convention (`method="weibull"`),
consistent with the boxplots and Mood's median summaries. This intentionally
changes Q1/Q3 from NumPy's default linear percentiles; p10/p50/p90 retain their
existing linear convention. Small-sample quartile positions outside the sample
are clipped to the minimum or maximum.

Run-chart up/down lengths count consecutive comparisons, excluding the starting
observation of each run. Flat comparisons belong to downward runs.
The first run no longer receives an extra point; other run statistics and
p-values are unchanged.

Size-two normal-range constants now use `d2(2)=2/sqrt(pi)` and
`d3(2)=sqrt(2-4/pi)` rather than rounded table entries. This improves precision
for I-MR and size-two Xbar-R; individual capability uses the same exact d2(2).
Within sigma, derived capability indices/PPM, control limits and signals near
those limits can therefore change slightly. Overall capability is unchanged.

### Statistical method selection

```python
print(py6sigma.xy_table_choice())
selection = py6sigma.select_statistical_method(
    y_type="continuous", x_type=None, objective="compare",
    samples=1, distribution="normal",
)
print(selection.candidates, selection.missing, selection.warnings)
```

The table gives illustrative scenarios and candidate methods. The method
selector distinguishes paired from independent observations and can request
additional information. It suggests options; it does not run tests or verify
their assumptions. `available` indicates that a method is implemented in
py6sigma, not that it is appropriate for the data. Terms, parameters, and
limitations are described in the [AI method-selection guide](README_AI.md).

### Control charts: I-MR, Xbar-R and Xbar-S

```python
import py6sigma

# Individual measurements in time order; moving ranges use adjacent pairs.
result = py6sigma.Analysis([10, 12, 11, 13, 12, 11, 10, 12]).i_mr_chart()
print(result)
figure = result.plot()  # Plotting is separate from calculation.

# Each row is one rational subgroup, in time order.
subgroups = [[9, 10, 11], [10, 11, 12], [8, 9, 10], [9, 11, 13]]
r_chart = py6sigma.xbar_r_chart(subgroups, name="Length")
s_chart = py6sigma.xbar_s_chart(subgroups, name="Length")
print(r_chart)
r_chart.plot()
s_chart.plot()

# Flat data can instead be divided into consecutive complete subgroups.
flat = [value for subgroup in subgroups for value in subgroup]
result = py6sigma.Analysis(flat).xbar_r_chart(subgroup_size=3)
# Also available: Analysis(flat).xbar_s_chart(subgroup_size=3)
py6sigma.show()
```

These are paired Shewhart charts with standard estimation methods:

| Chart | Sigma estimate | Upper panel | Lower panel |
| --- | --- | --- | --- |
| I-MR | Average moving range / d2(2) | Individual observations | Moving ranges of length 2 |
| Xbar-R | Bias-corrected pooled StDev by default; optionally average subgroup range / d2(n) | Subgroup means | Subgroup ranges |
| Xbar-S | Bias-corrected pooled StDev by default; optionally average subgroup sample StDev / c4(n) | Subgroup means | Subgroup sample StDevs |

Xbar-R and Xbar-S default to `sigma_method="pooled"`, using the pooled
standard deviation method with bias correction:

```python
result = py6sigma.xbar_r_chart(subgroups, sigma_method="pooled", tests="all")
# Also available: Analysis(flat).xbar_r_chart(3, sigma_method="pooled")
result = py6sigma.xbar_s_chart(subgroups, sigma_method="pooled", tests="all")
# Also available: Analysis(flat).xbar_s_chart(3, sigma_method="pooled")
```

For `m` equal-sized subgroups of size `n`, the pooled estimate is
`Sp = sqrt(mean(s_i**2))`, where each `s_i` is a subgroup sample standard
deviation. The corrected estimate is `sigma = Sp / c4(m*(n-1)+1)`.
The R-chart center is then `d2(n) * sigma`, not the observed average range;
its limits are `max(0, (d2(n)-3*d3(n))*sigma)` and
`(d2(n)+3*d3(n))*sigma`. For Xbar-S, the S-chart center is `c4(n)*sigma`,
not the observed average subgroup standard deviation; its limits are
`max(0, (c4(n)-3*sqrt(1-c4(n)**2))*sigma)` and
`(c4(n)+3*sqrt(1-c4(n)**2))*sigma`. Plotted means, ranges and subgroup
standard deviations are unchanged. To reproduce the previous defaults, explicitly
pass `sigma_method="rbar"` for Xbar-R or `"sbar"` for Xbar-S.
**Calls that omit this option now use pooled sigma and can produce different
control limits and special-cause signals.** This option does not apply to I-MR.
The report identifies the selected
estimator. Both methods assume a common within-subgroup standard deviation;
matching software settings does not validate that assumption.

All use 3-sigma limits and default to **Test 1 only**: a point strictly
outside its control limits. Points exactly on a limit do not signal.
The lower limit for ranges and standard deviations is truncated at zero.
Xbar limits use sigma/sqrt(n); S limits use c4 and sqrt(1 - c4²).
Size-two range constants use their exact normal-distribution formulas; larger
sizes use published d2/d3 tables. c4 uses the gamma formula.
Table rounding can cause small numerical differences from higher-precision
reference calculations for sizes above two.

Enable additional special-cause tests with `tests="all"` or select test
numbers, for example `tests=(1, 2, 5, 6)`:

```python
result = py6sigma.Analysis([10, 12, 11, 13, 12]).i_mr_chart(tests="all")
print(result)
result.plot()
# Also supported by xbar_r_chart(), xbar_s_chart(), and their Analysis methods.
```

| Test | Standard rule |
| --- | --- |
| 1 | One point strictly beyond 3 standard deviations from the center |
| 2 | 9 consecutive points on the same side of the center |
| 3 | 6 consecutive points all increasing or all decreasing |
| 4 | 14 consecutive points alternating up and down |
| 5 | 2 of 3 consecutive points beyond 2 standard deviations, on the same side |
| 6 | 4 of 5 consecutive points beyond 1 standard deviation, on the same side |
| 7 | 15 consecutive points within 1 standard deviation, either side |
| 8 | 8 consecutive points beyond 1 standard deviation, either side |

Tests 1-8 apply to I/Xbar panels; only selected Tests 1-4 apply to MR/R/S
panels. The same selection is applied to both panels after
restricting it to applicable tests. If none apply to the dispersion panel,
the report and warnings explicitly mark variation as not assessed.
Tests must be `"all"` or a non-empty iterable of integers 1-8; selections
are sorted and duplicates removed. Custom run lengths and zone thresholds
are not implemented.

A complete window is required. Signals identify the current observation
completing or extending a pattern, not every earlier contributing point.
Tests 5/6 flag that observation only if it is in the qualifying outer zone.
Values equal to the center break same-side runs; equal consecutive values
break trends and alternation. Tests 5/6/8 require strictly beyond the zone
boundary; Test 7 includes its 1-standard-deviation boundaries. Rule 8 does
not require observations on both sides. Enabling more tests increases
sensitivity but also the chance of false alarms.

The immutable result exposes `mean`, `sigma_within`, `subgroup_size`,
`estimation_method`, selected `tests`, and `warnings`. Each of `location` and `variation`
contains `points`, `indices`, `center_line`, `lower_control_limit`,
`upper_control_limit`, `out_of_control`, and `test_results`.
Each `ControlChartTestResult` contains `test`, `description` and
`out_of_control`. Panel-level `out_of_control` is the union of all selected
test failures, including points inside the control limits.
All indices are **1-based**;
the first moving range is associated with observation 2. `plot()` returns a
Matplotlib `Figure` with both panels, limit labels, and red squares for
signals. A point failing multiple tests is labeled with the
**lowest failed test number** to avoid clutter; the report retains every
per-test failure. Xbar, R and S center-line labels use mathematical notation:
X-double-bar, R-bar and S-bar, respectively.

I-MR requires at least two finite observations and a positive average moving
range. Subgroup charts require at least two equal-sized subgroups, each with
at least two finite observations, and positive estimated within-subgroup
variation. Xbar-R supports subgroup sizes 2 through 25; Xbar-S is generally
preferred above 8. Missing data, ragged subgroups, and incomplete trailing
subgroups are rejected, never dropped. Fewer than 25 observations/subgroups
trigger a preliminary-baseline warning; this is a rule of thumb, not a
guarantee that 25 is sufficient.

Choose rational subgroups and preserve collection order. Normal-theory limits
assume an approximately normal process and independent observations.
Interpret the MR/R/S chart first: unstable variation makes the I/Xbar limits
unreliable. No detected signal is not proof of statistical control. Control
limits are not specification limits and do not establish capability. Unlike
a hypothesis test, these charts do not use a selected confidence-level
conclusion. This implementation does not support variable
subgroup sizes, stages, historical parameters, transformations, or excluding
observations from parameter estimation.

### Attribute control charts: NP, P, C and U

```python
defectives = [10, 20, 50]        # Each item is either defective or nondefective.
sample_sizes = [100, 200, 100]   # A scalar also works for equal sample sizes.
p = py6sigma.p_chart(defectives, sample_sizes, name="Rejected parts")
np_result = py6sigma.np_chart(defectives, sample_sizes)
print(p)
p.plot()

defects = [10, 20, 50]          # An inspected item can have several defects.
c = py6sigma.c_chart(defects)   # Requires equal inspection exposure.
u = py6sigma.u_chart(defects, subgroup_sizes=[1, 2, 1])
print(c)
print(u)
c.plot()
u.plot()

# Matching Analysis methods interpret stored values as subgroup counts.
py6sigma.Analysis(defectives).np_chart(subgroup_sizes=100).plot()
py6sigma.Analysis(defects).u_chart(subgroup_sizes=[1, 2, 1]).plot()
py6sigma.show()
```

These are classical binomial (P/NP) and Poisson (C/U) charts, with **3-sigma
limits and Test 1 only**. All four return an `AttributeControlChartResult`.
It exposes `counts`, `subgroup_sizes`, the pooled `estimate`, plotted `points`,
`center_lines`, `lower_control_limits`, `upper_control_limits`, 1-based
`out_of_control` indices and `warnings`. Limits are recorded for **every
subgroup**, even when constant. Console output includes these values and a
conclusion; `.plot()` returns a separate single-panel Matplotlib `Figure`.
Variable limits are drawn as steps, with right-side labels identifying the
last subgroup's limits.

| Chart | Estimate | Center for subgroup i | Standard deviation for limits |
| --- | --- | --- | --- |
| P | pbar = sum(defectives) / sum(n) | pbar | sqrt(pbar * (1 - pbar) / n_i) |
| NP | Same pooled pbar | n_i * pbar | sqrt(n_i * pbar * (1 - pbar)) |
| C | cbar = mean(defects) | cbar | sqrt(cbar) |
| U | ubar = sum(defects) / sum(n) | ubar | sqrt(ubar / n_i) |

Limits are center +/- 3 standard deviations. Lower limits are truncated at
zero; P upper limits are capped at 1 and NP upper limits at the subgroup
size. P, NP and U accept either a constant `subgroup_sizes` value or one per
subgroup. NP supports varying sample sizes and a varying center
line; P is usually easier to interpret in that situation. C assumes equal
inspection exposure; use U when inspected quantities or opportunities vary.
U exposures may be fractional (for example, lengths or hours), but defect
counts must always be integers. Exposure units must remain consistent.

At least two subgroup counts are required. Counts must be finite,
nonnegative integers; P/NP sample sizes must be positive integers, with
defective counts no greater than the corresponding size. U exposures must
be finite and positive. Counts and P/NP sizes may be integral-valued floats.
Totals for counts and sizes/exposures must not exceed `2**53`. Missing,
mismatched, fractional-count, and otherwise invalid inputs are rejected.
All-zero baselines and all-defective binomial baselines are accepted with
an explicit **zero model variance / collapsed limits** warning. Limits from
fewer than 25 subgroups are flagged as preliminary; expected counts below 5
trigger a normal-approximation warning. Neither rule of thumb is a guarantee
of an adequate baseline.

Preserve collection order. The binomial model requires independent binary
classifications with a common probability; the Poisson model requires
independent defect occurrences at a common rate per inspection unit.
These assumptions are **not checked automatically**. Overdispersion or
underdispersion can invalidate the classical limits; investigate the process
and consider Laney P'/U' charts when appropriate (not implemented).
No signal does not prove control. Tests 2-8, historical parameters, stages,
baseline exclusions and Laney corrections are not implemented.

### Control chart selection help

The following helpers provide preliminary guidance, not an automatic analysis:

```python
print(py6sigma.control_chart_choice())  # Overview of all seven chart families.
selection = py6sigma.select_control_chart(
    data_type="attribute", attribute_type="defects", constant_size=False,
)
print(selection.candidates)  # U: defects per unit with varying exposure.
print(selection.missing)
print(selection.warnings)

selection = py6sigma.select_control_chart(data_type="continuous", subgroup_size=5)
# Xbar-R; subgroup_size=1 gives I-MR, and subgroup_size >= 9 gives Xbar-S.
```

Specify `attribute_type="defectives"` for binary item classifications or
`"defects"` for multiple defects per item. For attributes, `constant_size`
means equal numbers inspected (defectives) or equal inspection exposure
(defects), not equal observed counts. Equal sizes permit NP or P; varying
sizes favor P. Equal exposure permits C or U; varying exposure requires U.
Continuous subgroup charts currently require equal subgroup sizes; passing
`constant_size=False` marks their candidate as unavailable. Omitted metadata
is requested through `missing`, never guessed from numeric values.
`available` means implemented, not validated as appropriate for the process.

### One-proportion test

```python
import py6sigma

result = py6sigma.one_proportion_test(
    events=129, trials=421, hypothesized_proportion=0.56,
    alternative="greater", confidence_level=0.95, name="Event",
)
print(result)
print(result.sample_proportion, result.confidence_interval, result.p_value)

# Alternatively, use individual binary observations (0 or 1):
result = py6sigma.Analysis([0, 1, 1, 0, 1]).one_proportion_test(
    0.5, event=1, alternative="two-sided",
)
```

By default, the two-sided test and interval use the adjusted Blaker
exact method. One-sided alternatives (`"less"` and `"greater"`) use exact
binomial tests and one-sided Clopper-Pearson confidence limits; the unused
endpoint of `confidence_interval` is 0 or 1. Omit
`hypothesized_proportion` for a confidence interval without a hypothesis test.
The result records the method, counts, sample proportion, interval and
optional p-value. Conclusions use the selected confidence level and do not
interpret a failure to reject as proof of the null hypothesis.

Summarized event and trial counts must be integers with
`0 <= events <= trials`, `1 <= trials <= 2**53`. Raw data must contain
only 0 and 1; `event` selects which value is counted. Missing values are
rejected. All-zero and all-one samples are accepted. The null proportion
must be between 0 and 1, inclusive. Valid inference assumes independent
trials with a common event probability; a representative random sample is
needed for population generalization. This is not a test of counts of defects
per unit. Wilson-score intervals and other optional methods are not implemented.

### Two-proportion test

```python
result = py6sigma.two_proportion_test(
    events1=725, trials1=802, events2=573, trials2=712,
    hypothesized_difference=0, alternative="two-sided",
    confidence_level=0.95, name1="Sample 1", name2="Sample 2",
)
print(result)
print(result.difference, result.confidence_interval)
print(result.statistic, result.p_value, result.fisher_p_value)

# Raw binary data: use the same event definition in both independent samples.
result = py6sigma.Analysis([1, 0, 1, 1, 0]).two_proportion_test(
    [0, 1, 0, 0, 0, 1], event=1, name1="Before", name2="After",
)
```

The difference is always **p1 - p2**. The default Z-test uses separate
proportion estimates. Set `pooled=True` to use a pooled test
estimate; this requires a zero hypothesized difference. The confidence interval
always uses separate estimates (Wald normal approximation), even for a pooled
test. No continuity correction is applied. Alternatives are `"two-sided"`,
`"less"` (upper bound), and `"greater"` (lower bound). The unused endpoint
of a one-sided interval is infinite. Wald bounds are not clipped to [-1, 1]
and may exceed that parameter range.

For a zero hypothesized difference, Fisher's exact test is also reported,
with a separate conclusion. Its two-sided p-value uses SciPy's probability
ordering, including tables with probability equal to the observed table.
Fisher's test does not provide the displayed Wald confidence interval.
For a nonzero hypothesized difference, Fisher's test is not applicable.
The report warns if either sample has fewer than five events or non-events.
If an estimated standard error is zero, the affected Z-test or confidence
interval is explicitly unavailable rather than showing misleading certainty;
Fisher's result remains available for a zero null difference.

Both samples must be independent, with independent binary trials and a common
event probability within each population. These are not paired-proportion or
defects-per-unit tests. Counts must be integers with positive trial counts,
events between zero and trials, and at most 2**53 combined trials. Raw data
must contain only 0 and 1; missing values are rejected. The hypothesized
difference must be between -1 and 1. Failure to reject does not prove equal
proportions.

### One-variance test

```python
import py6sigma

measurements = py6sigma.Analysis([12, 13, 11, 15, 18, 14, 16, 11, 13, 17])
result = measurements.one_variance_test(
    hypothesized_std_dev=2,
    alternative="two-sided",
    confidence_level=0.95,
)
print(result)
print(result.statistic, result.degrees_of_freedom, result.p_value)
print(result.confidence_interval)
print(result.bonett_p_value, result.bonett_confidence_interval)
```

The test compares the population standard deviation (and equivalently its
variance) with `hypothesized_std_dev`, which must be positive. `alternative`
accepts `"two-sided"` (different), `"less"` (lower), or `"greater"` (higher).
The report includes the variable name and descriptive statistics, and a row for
each of the Bonett and Chi-Square methods, with confidence bounds for both
standard deviation and variance and a p-value. Bonett has no test statistic; the Chi-Square
method reports its statistic and degrees of freedom. For backward compatibility,
`statistic`, `degrees_of_freedom`, `p_value`, and `confidence_interval` refer to
the Chi-Square method; Bonett values are available through
`bonett_p_value` and `bonett_confidence_interval`. `name` defaults to the
`Analysis` object's name.

The Bonett method is intended for continuous data and is generally preferable
when normality is uncertain. The Chi-Square method assumes independent
observations from a normal population and is highly sensitive to non-normality.
The report labels these methods `(any continuous distribution)` and
`(normal)`, respectively.
The report states the hypotheses and gives a separate conclusion for each
method at `alpha = 1 - confidence_level`; unavailable p-values have no conclusion.
At least two observations and nonzero sample variation are required. The
Bonett interval is unavailable when its normal quantile is greater than or
equal to the sample size.

### Two-variance test

```python
import py6sigma

first = py6sigma.Analysis([81, 77, 75, 74, 86, 90, 62, 73])
result = first.two_variance_test(
    [89, 64, 35, 68, 69, 55, 37, 57],
    name1="Hospital A", name2="Hospital B",
    hypothesized_ratio=1, alternative="two-sided",
)
print(result)
for method in result.methods:
    print(method.name, method.p_value, method.confidence_interval)
```

The hypothesis concerns the ratio of population standard deviations,
`sigma1 / sigma2`; the corresponding ratio of variances is its square.
Use `"less"`, `"greater"`, or `"two-sided"` for `alternative`. The report
shows standard-deviation and variance ratio bounds together with each method.
Each method's `confidence_interval` is on the standard-deviation ratio scale;
for one-sided intervals the unbounded endpoint is 0 or infinity. A Levene
bound that does not exist is displayed as `N/A` (its numeric endpoint is
`nan` for a lower bound or `inf` for an upper bound).

By default, the test reports F, Bonett and median-based Levene methods together
for two independent continuous samples. Pass `normal=False` for Bonett and Levene only,
or `normal=True` for F only.
Reports label F `(normal)` and Bonett and Levene `(any continuous distribution)`.
Each method receives its own conclusion at `alpha = 1 - confidence_level`.
The F-test requires normally distributed data and is highly sensitive to
departures from normality; reporting it does not establish that assumption.
Both samples need at least two observations and positive finite variance;
Levene also needs positive within-group variation in the median deviations.
Bonett requires at least six observations per sample; its statistic is
reported only for balanced samples. If Bonett cannot be calculated due to
sample size or an unsupported confidence level, the default report displays
`N/A` and explains why; its `confidence_interval` and `p_value` are `None`
and `unavailable_reason` gives the explanation. With `normal=False`, these
conditions raise `ValueError`. For one-sided Bonett or Levene bounds the
confidence level must be at least 0.5; for Bonett the normal critical value
must also be smaller than both sample sizes.

### Test for equal variances

```python
import pandas as pd
import py6sigma

data = pd.read_excel("measurements.xlsx")
result = py6sigma.Analysis(data["Measurement"]).test_equal_variances(
    data["Group"], name="Measurement", group_name="Group"
)
print(result)
result.std_dev_interval_plot()
py6sigma.show()
```

The test compares two or more independent continuous groups. The report and
plot show the median-based Levene test and Bartlett test (F for two groups),
with Bonferroni-adjusted Bonett confidence intervals in the report. Bartlett
and F require normal data and are sensitive to non-normality. Levene is
labelled `(any continuous distribution)`, including normal data. The
multiple-comparisons result
remains available in `result.tests` but is not shown in the report or plot; it
assumes common population kurtosis. Its group comparison intervals are
available as `result.groups[i].comparison_interval` for three or more groups;
they compare groups and are not confidence intervals for population standard
deviations.
The report concludes separately for Levene and Bartlett (or F) using
`alpha = 1 - confidence_level`.

`std_dev_interval_plot()` displays horizontal Bonferroni intervals and sample
standard deviations, ordered by group label. By default it uses normal-theory
chi-square intervals; these can
differ from the Bonett intervals in the printed report. Use
`std_dev_interval_plot(method="bonett")` to plot the reported intervals
instead. The method returns a Matplotlib `Axes` and accepts an optional `ax`.
Unavailable Bonett intervals are identified next to their group labels.

Each group must have at least two observations and positive finite variance.
The two-group multiple-comparisons test additionally requires at least six
observations per group. If an individual Bonett confidence interval cannot
be calculated, it is displayed as `N/A`. When a multiple-comparison p-value or
interval is outside the numerical range, an error is raised instead of
reporting an invalid result.

### Mann-Whitney test

```python
import py6sigma

result = py6sigma.Analysis([22, 24, 25, 29, 30]).mann_whitney_test(
    [16, 21, 22, 23], name1="Sample 1", name2="Sample 2",
    alternative="two-sided", confidence_level=0.95,
)
print(result)
print(result.w_statistic, result.u_statistic, result.p_value)
```

Compares two independent samples without assuming normality. The report uses
the first sample's rank sum W and a continuity-corrected normal approximation,
with both unadjusted and tie-adjusted p-values when pooled observations are
tied. `p_value` is the adjusted result; `p_value_unadjusted` is also available.
The report concludes using `p_value` and significance level
`1 - confidence_level`. Use `"two-sided"`, `"less"`, or `"greater"` for
`alternative`.

The difference estimate is the median of all pairwise differences (first
sample minus second), not necessarily the difference of the sample medians.
The approximate confidence interval or one-sided bound uses unadjusted
normal-theory rank cutoffs; `achieved_confidence` reports its nominal
approximate level. It can be unbounded for small samples. Ties can affect
its coverage. A median-difference or location-shift interpretation requires
similarly shaped distributions; the null of identical distributions is
stronger than equality of medians. All observations must be finite, each
sample needs at least two observations, and pooled ranks must vary.

### Linear and polynomial regression

```python
import py6sigma

response = py6sigma.Analysis([4, 5, 5.5, 9, 8, 11, 11, 13])
result = response.linear_regression(
    [1, 2, 4, 5, 7, 8, 10, 11],
    response_name="Output", predictor_name="Input", confidence_level=0.95,
)
print(result)
print(result.coefficients, result.fitted_values, result.residuals)
result.fitted_line_plot()
result.residual_plots()

# Fit a quadratic (degree=2) or cubic (degree=3) model instead:
quadratic = response.linear_regression(
    [1, 2, 4, 5, 7, 8, 10, 11], degree=2,
    response_name="Output", predictor_name="Input",
)
print(quadratic)
quadratic.fitted_line_plot()
py6sigma.show()
```

Fits one continuous predictor and an intercept using ordinary least squares.
`degree=1` is the default linear model; `degree=2` and `degree=3` include
all lower-order terms. Polynomial fits center and scale the predictor before
estimation and report coefficients in the original units.
The report includes the regression equation, coefficient estimates and
confidence intervals, slope test, S, R-Sq, adjusted and predicted R-Sq, and
an ANOVA table. A lack-of-fit test is included when there are replicated
predictor values and enough distinct levels. Predicted R-Sq uses leave-one-out
residuals; a negative value is displayed as 0%, but the raw
value remains available as `predicted_r_squared`. It is unavailable when a
leave-one-out fit has no or numerically insufficient predictor variation.

For the linear model, the conclusion tests whether the slope differs from
zero. For polynomial models, the overall F-test tests whether all non-constant
coefficients are zero; it does not establish that the higher-order terms are
needed. Each coefficient has its own conditional t-test. Tests use
`alpha = 1 - confidence_level`, and the conclusion also describes the observed
variation explained by the model alongside adjusted R-Sq. `fitted_line_plot()` displays
the original observations, fitted line, equation and model summary; it returns
a Matplotlib `Axes` and accepts an optional `ax`. A regression association does not establish
causation. Inference assumes independent, normally distributed errors with
constant variance and a correctly specified relationship. Inspect the
four residual plots for violations; they do not prove the assumptions hold.
When residual variation is zero or numerically indistinguishable from zero,
coefficient intervals and significance tests are unavailable. A lack-of-fit
test is also unavailable if pure error variance is zero. At least three
finite paired observations are required for a linear fit, four for quadratic,
and five for cubic. Each degree also needs at least `degree + 1` distinct,
well-conditioned predictor values and a nonconstant response. Missing values
are rejected rather than dropped independently. Avoid extrapolating beyond
the observed predictor range.

### Correlation analysis

```python
import py6sigma

analysis = py6sigma.Analysis([45, 78, 24, 51, 13, 13])
result = analysis.correlation_analysis(
    [23, 25, 25, 25, 34, 30], name1="A", name2="B",
    method="spearman", confidence_level=0.95,
)
print(result)
print(result.pairs[0].coefficient, result.pairs[0].p_value)

# To analyze all pairs among three variables:
result = analysis.correlation_analysis(
    {"B": [23, 25, 25, 25, 34, 30], "C": [6, 8, 3, 4, 2, 5]},
    name1="A",
)
```

Choose `method="pearson"` (the default) for linear correlation or
`method="spearman"` for rank/monotonic correlation. Each pair is tested
against zero using a two-sided p-value, and the report gives a conclusion
at `alpha = 1 - confidence_level`. It also describes the observed sample
correlation: below 0.2 in absolute value as weak, 0.2 to below 0.8 as
positive or negative, and 0.8 or above as strong (with perfect or near-perfect
values identified separately). These are descriptive rules of thumb, not
universal thresholds or tests of the population correlation. A weak sample
correlation is not proof of no relationship; significance is assessed
separately. Conclusions describe association, not causation. Pearson
inference assumes independent pairs from a bivariate normal population.
Spearman uses average ranks for
ties and a t approximation; small samples and ties can affect its
accuracy. Correlation does not establish causation.

Confidence intervals use Fisher's transformation, with the Bonett-Wright
standard-error adjustment for Spearman. They are unavailable for three pairs
or when the coefficient is numerically indistinguishable from ±1. With
multiple variables, all pairwise tests and intervals are individual and
unadjusted for multiplicity. Variables must have distinct names, the same
number of finite observations in corresponding order, and nonconstant values;
at least three pairs are required. Missing data are rejected,
not removed automatically.

### Chi-square test for association

```python
import py6sigma

result = py6sigma.chi_square_test(
    [[3, 20, 4], [3, 22, 12]],
    row_labels=["Males", "Females"],
    column_labels=["Slight", "Moderate", "A Lot"],
    row_name="Group", column_name="Response category",
    confidence_level=0.95,
)
print(result)
print(result.methods[0].statistic, result.methods[0].p_value)
```

The input is a rectangular two-way table of observed counts, not raw
categorical observations. It needs at least two rows and two columns, finite
nonnegative integer counts, and positive row and column totals. Missing
counts are rejected. The count total must not exceed 2**53. Optional labels
must match the dimensions and be distinct within each axis. A pandas table
can be supplied as `table.to_numpy()` with `table.index` and `table.columns`
as labels.

The null hypothesis is independence; the alternative is association. The
report gives observed and expected counts, totals, Pearson and likelihood-ratio
statistics and separate conclusions. The result also exposes individual
Pearson cell contributions. Yates' correction is not applied
and p-values are unavailable if any expected count is below 1. The report
warns whenever an expected count is below 5 because the approximation can
be unreliable. Observations must be independent and categories mutually
exclusive; structural zeros require a different analysis. Failure to reject
independence is not proof of independence, and association does not establish
causation. This is not a goodness-of-fit or paired-categorical test.

### Kruskal-Wallis test

```python
result = py6sigma.Analysis(values).kruskal_wallis_test(
    groups, name="Response", group_name="Factor", confidence_level=0.95
)
print(result)
print(result.statistic, result.p_value, result.groups)
```

The test compares ranks across two or more independent groups without assuming
normality. It reports each group's median, mean rank, and descriptive z-value.
The z-values compare each group's mean rank with the pooled mean rank; they
are not pairwise tests.
The printable table sorts numeric groups numerically and text groups
alphabetically; `result.groups` retains their first-appearance order.
Ranks use the pooled observations and average ranks for ties. With ties, the
report gives both unadjusted and tie-adjusted H statistics, approximate
chi-square p-values, and separate conclusions; `statistic` and `p_value`
are tie-adjusted. All-identical observations are rejected.

The null hypothesis is that group distributions are identical. A significant
result suggests a rank difference, but does not identify which groups differ
or establish causation. Interpreting the result as a median difference requires
similarly shaped distributions. Independence
is essential, and the chi-square approximation can be unreliable with fewer
than five observations in any group; the report warns in that case. No exact
test or pairwise comparisons are provided. Non-rejection does not prove equality.

### Mood's median test

```python
import py6sigma

weights = [22, 18, 22, 24, 16, 18, 19, 15, 21, 26, 16, 25, 17]
temperatures = [38] * 7 + [42] * 6
result = py6sigma.Analysis(weights).moods_median_test(
    temperatures, name="Weight", group_name="Temperature", confidence_level=0.95,
)
print(result)
print(result.statistic, result.p_value, result.groups)
```

Tests for a difference among two or more independent groups using a Pearson
chi-square test without continuity correction, based on counts above and below
the pooled median. The alternative is that at least one median differs;
interpretation in terms of medians assumes independent continuous observations
and similarly shaped distributions with similar spreads. The chi-square
approximation can be unreliable with small expected counts; the report warns
when any is below 5.

By default, observations tied with the pooled median count below (`<=`);
`ties="above"` counts them above (`>=`). The tie side is not switched
automatically. A table with an empty row raises an error. Each group needs
at least two observations; smaller groups raise an error.

Group IQRs use n+1 interpolated percentiles. Median intervals use the
same nonlinear interpolation as the one-sample sign test when possible.
Otherwise the nearest finite exact order-statistic interval is reported, with
its achieved confidence, which can differ from the requested level for small
groups. Intervals are individual, not simultaneous.

### One-sample sign test

```python
import py6sigma

analysis = py6sigma.Analysis([17.1, 17.2, 17.4, 17.5, 17.6, 17.7,
                              17.7, 17.9, 18.1, 19.0, 19.1, 19.2])
result = analysis.one_sample_sign_test(18, name="Chromium")
print(result)
print(result.p_value, result.confidence_intervals)
```

Tests a population median from independent continuous observations without
assuming normality. Use `"two-sided"`, `"less"`, or `"greater"` for
`alternative`. Observations equal to the hypothesized median are omitted
from the test; if all are equal, the p-value is unavailable (`None`).
For up to 50 non-tied observations the p-value is exact; above 50 it uses
a continuity-corrected normal approximation.

The report also shows two-sided median confidence intervals, independently of
the test alternative, using all observations. It gives the closest exact
order-statistic intervals and, when possible, nonlinear
interpolation at the requested confidence level. Each interval exposes
`bounds`, `confidence_level` (achieved coverage), and 1-based `positions`
(`None` for interpolation). Bounds may be infinite for small samples.
If interpolation is not possible, only the available exact intervals are
shown. The coverage and p-value interpretation assume independent continuous
observations; ties or discrete data can affect that interpretation.
The conclusion uses `alpha = 1 - confidence_level`; it is unavailable when
all observations equal the hypothesized median.

### One-sample t-test

```python
import py6sigma

analysis = py6sigma.Analysis([12, 13, 11, 15, 18, 14, 16, 11, 13, 17])
result = analysis.one_sample_t_test(
    hypothesized_mean=15,
    alternative="two-sided",
    confidence_level=0.95,
)
print(result)
print(result.statistic, result.degrees_of_freedom, result.p_value)
print(result.confidence_interval)
```

The test compares a population mean with the supplied hypothesized mean.
`alternative` can be `"two-sided"` (different), `"less"` (lower), or
`"greater"` (higher). `confidence_level` is a proportion strictly between 0
and 1. The confidence interval is two-sided or one-sided according to the
alternative; the unbounded endpoint is `-inf` or `inf`. The result also
includes N, the sample mean and standard deviation, and the standard error.
At least two observations and nonzero variation are required.
`print(result)` displays a rounded table; the numeric attributes retain their
precision. The conclusion compares the unrounded p-value with
`1 - confidence_level` and refers to the selected alternative. It is valid
under the test assumptions.

When data are loaded with `Analysis.from_excel`, the column name is used
automatically. Otherwise, the default name is `Data`, and it can be changed
with `name=`.

The test assumes independent observations and an approximately normal
population. Strong skewness and outliers are especially concerning for small
samples. Choose the alternative before examining the results. A large p-value
does not prove that the means are equal.

### Two-sample t-test for independent samples

```python
import py6sigma

group_a = py6sigma.Analysis([12, 13, 14, 15, 16])
result = group_a.two_sample_t_test(
    [15, 16, 17, 18, 19],
    alternative="greater",
    confidence_level=0.95,
    equal_var=True,
)
print(result)
print(result.mean_difference, result.statistic, result.p_value)
print(result.confidence_interval)
```

The test compares the mean difference `group_a - group_b` with zero. By
default, it uses Welch's t-test, which does not assume equal variances.
`equal_var=True` selects the pooled-variance test. `alternative` accepts
`"two-sided"`, `"less"`, or `"greater"`; the confidence interval matches the
alternative and has an infinite endpoint for a one-sided test. The result
includes group sizes, means and standard deviations, the estimated difference,
standard error, degrees of freedom, t statistic, p-value, and confidence
interval. Set `name1=` and `name2=` to label the groups; `name1` defaults to
the name of the `Analysis` object, for example when it is loaded with
`Analysis.from_excel`.

The groups must be independent, contain at least two finite observations each,
and have a nonzero standard error. The example uses `alternative="greater"` to
test whether the first mean exceeds the second, and `equal_var=True` to request
the pooled-variance calculation shown in the output. Use this option only when
the equal-variance assumption is appropriate; Welch's test is the default.
The t-test assumes independent observations and
approximately normal distributions within each group, especially for small
samples. This test is not for paired observations.

### One-way ANOVA

For a standalone interval plot of sample means, without running ANOVA:

```python
ax = py6sigma.interval_plot(
    [12, 13, 14, 15, 11, 12],
    groups=["A", "A", "A", "B", "B", "B"],
    name="Measurement", group_name="Machine",
)
# Also: py6sigma.Analysis(values).interval_plot(groups=groups)
# Separate samples: py6sigma.interval_plot({"A": sample_a, "B": sample_b})
py6sigma.show()
```

By default the plot labels each sample mean and shows separate, two-sided 95%
t confidence intervals. Set `confidence_level` between 0 and 1, `pooled=True` to use a
pooled within-group standard deviation and degrees of freedom, or
`bonferroni=True` for simultaneous intervals. A standalone sample or one
categorical grouping variable is supported; mappings allow unequal sample
lengths. Individual intervals require at least two observations per group;
pooled intervals require at least one within-group degree of freedom.
Zero standard errors produce a warning and collapsed intervals.

The t intervals assume independent observations and approximately normal
populations within groups; pooled intervals also assume a common variance.
Interval overlap is not a substitute for an appropriate test of differences.
Paired, multilevel-grouped, one-sided and standard-error plots are not
implemented in this function.

```python
import py6sigma

measurements = py6sigma.Analysis([12, 13, 14, 15, 11, 12, 10, 11, 13])
groups = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
result = measurements.one_way_anova(
    groups,
    group_name="Machine",
    name="Measurement",
    significance_level=0.05,
)
print(result)
print(result.f_statistic, result.p_value)
ax = result.mean_interval_plot()
py6sigma.show()
```

The test compares the means of two or more independent groups. `groups` must
contain one valid, non-empty category for each observation. The ANOVA table
reports between-group and within-group sums of squares, degrees of freedom,
mean squares, the F statistic, and p-value. It also reports S (the pooled
within-group standard deviation), R-Sq, adjusted R-Sq, and each group's N,
mean, and standard deviation. `mean_interval_plot()` separately plots
individual confidence intervals for the means using the pooled standard
deviation; these are not simultaneous pairwise intervals. `name` labels the
response and defaults to the `Analysis` object's name. `group_name` labels the
grouping factor. `significance_level` is a proportion between 0 and 1,
exclusive, and defaults to 0.05.

The test assumes independent observations, approximately normal residuals,
and equal population variances. Check these assumptions and the study design
before interpreting the result. A significant result indicates that not all
group means are equal; it does not identify which groups differ. Pairwise
comparisons and post-hoc tests are not included.

### One-way analysis of means

```python
result = py6sigma.Analysis(values).one_way_anom(
    groups, name="Measurement", group_name="Machine", significance_level=0.05
)
print(result)
ax = result.plot()
py6sigma.show()
# Also: py6sigma.one_way_anom(values, groups)
```

Normal-theory ANOM compares each group mean with the sample-size-weighted
grand mean using a pooled within-group standard deviation. Points outside their
decision limits are flagged; unequal sample sizes produce different limits for
each group. The result provides the group means, limits, signals, critical value
and method. The plot shows the grand mean and the decision-limit values at the
right edge; when limits differ, those values belong to the final group. All
group-specific limits are available in the result. For caller-supplied axes,
use a layout that leaves room for labels outside the plot. A lack of signals
does not establish equality. These are decision limits, not
process-control limits or pairwise confidence intervals; p-values are not
calculated.

The method assumes independent observations, approximately normal distributions
within groups, and equal population variances. It requires at least two groups,
positive within-group variation, and at least one residual degree of freedom.
The two-group balanced case uses a t critical value. Other balanced cases with
alpha from 0.001 to 0.1 use numerical integration of the ANOM distribution,
limited to 30 groups. The reported uncertainty is an approximate estimate,
not a guaranteed error bound; a nonconvergent calculation or a decision too
close to its estimated numerical uncertainty raises an error. Unequal sizes, or
balanced designs outside that alpha range, use a Sidak-type t approximation.
The balanced critical values are not certified against every design or alpha.

### Paired t-test

```python
import py6sigma

before = py6sigma.Analysis([12, 14, 11, 15, 13])
after = [10, 13, 10, 12, 12]
result = before.paired_t_test(
    after,
    alternative="two-sided",
    confidence_level=0.95,
    name1="Before",
    name2="After",
)
print(result)
print(result.mean_difference, result.statistic, result.p_value)
print(result.confidence_interval)
```

The test compares paired observations by calculating the difference
`first - second` for each pair, then testing whether the population mean
difference is zero. `alternative` accepts `"two-sided"`, `"less"`, or
`"greater"`; `confidence_level` is a proportion between 0 and 1, exclusive.
The output includes the sample summaries, difference summary, t statistic,
p-value, degrees of freedom, and matching confidence interval. `name1` defaults
to the first `Analysis` object's name; `name2` defaults to `"Data 2"`.

The two samples must have the same number of finite observations, in matching
pair order, with at least two pairs. The paired differences must have nonzero
variation. The test assumes independent pairs and an approximately normal
distribution of the differences; assess the differences rather than the two
samples separately. Do not use this test for independent groups.

### Pareto chart

```python
import py6sigma

# Counts by category:
ax = py6sigma.pareto_chart(
    {"Delay": 42, "Data entry error": 21, "Other": 7},
    name="Defects",
)
ax.figure.savefig("pareto.png", dpi=180)
py6sigma.show()
```

You can also provide raw observations:
`py6sigma.pareto_chart(["Scratch", "Burr", "Scratch"])`, or parallel category
and frequency columns: `py6sigma.pareto_chart(categories, frequencies=counts)`.
For example, to read an Excel workbook with pandas:

```python
import pandas as pd
import py6sigma

data = pd.read_excel("my_defects.xlsx", sheet_name=0)
ax = py6sigma.pareto_chart(data["Defect"], frequencies=data["Count"])
py6sigma.show()
```

Categories must be non-empty strings or finite numbers; frequencies must be
non-negative integers with a positive total. Repeated categories are summed.
Missing or invalid values raise an error, so clean the data explicitly before
analysis. The function returns a Matplotlib axis and also accepts `ax=`.

Bars are sorted by descending frequency; ties retain their order of appearance.
The chart displays counts, percentages, and cumulative percentages. By default,
after the cumulative total exceeds 95%, the remaining categories are combined
in a final "Other" bar. Set `combine_after=90` (or `0.9`) to choose another
threshold, or `combine_after=None` to display every category separately. If a
category is already named "Other", a distinct label is used for the combined
bar. Grouped Pareto charts and cost-weighted Pareto charts are not yet
supported.

The `histogram`, `boxplot`, `run_chart`, and `normality_test` methods optionally
accept a `matplotlib.axes.Axes` and return that axis; they do not display figures
automatically. `py6sigma.show()` displays figures using the configured
Matplotlib backend.

### Scatter plot

```python
import py6sigma

ax = py6sigma.scatter_plot(
    [1, 2, 3, 4], [3, 5, 6, 9],
    x_name="X", y_name="Y",
)
py6sigma.show()
```

By default, the plot shows each `(x, y)` pair without a fitted line. Both
sequences must be numeric, finite, non-empty, and the same length. Handle
missing values while preserving row alignment. `groups=...` distinguishes
categories; use `group_name=...` to label the legend. `regression=True` adds a
linear regression line for each group (or one line when there are no groups);
each group must then contain at least two distinct X values. The function
returns a Matplotlib axis and also accepts `ax=`.
A scatter plot association does not establish causation. Plots for multiple
variable pairs and multilevel groups are not yet supported.

### Boxplot

`analysis.boxplot(name="Measurement")` displays the median, quartiles, and
outliers. Quartiles are interpolated at ranks
`(n + 1) × 0.25` and `(n + 1) × 0.75`, bounded by the extreme observations.
Whiskers extend to the most extreme observations no more than 1.5 times the
box's interquartile range away; values beyond them are marked with asterisks.
This quartile calculation matches `descriptive_statistics()`. To compare
groups, provide a category for each
observation in the same order:

```python
import py6sigma

analysis = py6sigma.Analysis([2, 3, 4, 5, 6, 8])
analysis.boxplot(
    name="Measurement",
    groups=["A", "A", "A", "B", "B", "B"],
    group_name="Group",
    reference_lines=[4],
)
py6sigma.show()
```

`reference_lines` optionally adds horizontal lines at the specified values on
the measurement scale. Groups are displayed in order of appearance. Missing or
invalid group values raise an error. Multilevel groups are not yet supported.
Interpret small samples cautiously, particularly below 20
observations.

### Import an Excel column

Use your own Excel workbook containing a numeric `Measurement` column:

```python
import py6sigma

analysis = py6sigma.Analysis.from_excel(
    "my_data.xlsx",
    column="Measurement",
)
analysis.run_chart()
analysis.normality_test()
result = analysis.capability(usl=20)
print(result)
figure = analysis.capability_analysis_normal(usl=20, name="Measurement")
figure.savefig("capability_analysis_normal.png", dpi=180)
py6sigma.show()
```

`sheet_name` is optional and defaults to the first worksheet. Empty cells are
ignored and the order of other rows is preserved. Non-numeric or non-finite
values, a missing column, or a missing file or worksheet raise an error. Excel
formulas must have calculated values saved in the workbook.

### Normal capability analysis for individual measurements

`capability(lsl=..., usl=...)` returns numeric results;
`capability_analysis_normal(lsl=..., usl=...)` returns a Matplotlib figure
with a histogram, fitted distributions, and results. Provide at least one
specification limit in the same unit as the data. With one limit, Cp and Pp
are undefined (`None` / `N/A`); Cpk and Ppk use the available limit. Values
equal to a specification limit are considered conforming. The optional `name`
parameter labels the chart and its horizontal axis. Use `bins` to select the
number of histogram bins, for example `bins=16`; bins are selected
automatically by default. This setting does not affect the indices or PPM.

This first release handles **individual measurements** in collection order. It
estimates the within-process standard deviation as the average moving range of
two consecutive observations divided by `d2(2)=2/sqrt(pi)`, and the overall standard
deviation as the sample standard deviation (`ddof=1`). Cp/Cpk use the former;
Pp/Ppk use the latter. Observed PPM are calculated from the data; expected PPM
assume a normal distribution and are calculated separately using both standard
deviations. Verify process stability and the normal model before interpreting
these estimates; a normality test alone does not establish these assumptions.
Subgroups larger than one, transformations, confidence intervals, and target-
based indices are not yet supported.

### Calculate sigma levels from defects

```python
import py6sigma

result = py6sigma.sigma_level(dpo=0.02275)
# Or: 91 defects across 1,000 units with 4 opportunities per unit
result = py6sigma.sigma_level(
    defects=91, opportunities_per_unit=4, units=1000
)
print(result.dpo, result.dpmo, result.z_lt, result.z_st)
```

DPO is a rate between 0 and 1, not a defects-per-million count:
`DPO = defects / (opportunities per unit × units)` and
`DPMO = DPO × 1,000,000`. The calculation assumes the same integer number of
opportunities for every unit and at most one defect per opportunity. Do not
mix DPO with multiple defects counted for a single opportunity.

The convention is `Zlt = Φ⁻¹(1 − DPO)` (one-sided tail) and `Zst = Zlt + 1.5`.
It treats the supplied DPO as a long-term rate. The 1.5 shift is a conventional
assumption, not a measurement of the actual shift, so Zst is a conventional
estimate. If DPO instead represents short-term performance, the normal
conversion corresponds to Zst and this convention should not be used as-is.
For DPO equal to 0 or 1, the corresponding levels are `+inf` or `-inf`;
observing zero defects does not prove infinite performance.

From the command line, analyze a numeric `CycleTime` column in a CSV file:

```shell
python -m py6sigma --file data.csv --column CycleTime --lsl 10 --usl 20
```

Specification limits are optional and can be supplied separately. Use
`--no-plots` to suppress charts. Empty CSV cells are ignored; other invalid
values raise an error. The `py6sigma` command is also available when the Python
scripts directory is on `PATH`.

## Statistical details

- Data must be finite and one-dimensional. Descriptive standard deviation is
  the sample standard deviation (`ddof=1`); skewness and kurtosis of constant
  data are undefined (`nan`). Kurtosis is Fisher's excess kurtosis relative to
  the normal distribution.
- The runs test removes observations equal to the median and uses the
  statsmodels normal approximation with continuity correction. At least three
  remaining observations, with values on both sides, are required.
- `run_chart_statistics()` separately calculates statistics shown on the run
  chart: runs about the median and increasing/decreasing runs, expected counts,
  and approximate one-sided p-values. Points equal to the median count as
  below; consecutive equal values count as decreasing. Increasing/decreasing
  run lengths count consecutive comparisons, excluding each run's starting
  observation. P-values use normal approximations without continuity
  correction. Ties, especially consecutive ties, and small samples can make
  them unreliable. An unavailable statistic is `None` in the result and `N/A`
  on the chart. This calculation intentionally differs from `run_test()`.
- Shapiro-Wilk returns a statistic and p-value. Anderson-Darling returns a
  statistic and critical values by significance level, not a p-value. Failure
  to reject normality does not prove that the data are normal.
  `run_test`, `shapiro_test`, and `anderson_test` print hypotheses and
  conclusions and accept `significance_level` (default 0.05). Anderson-Darling
  supports 0.15, 0.10, 0.05, 0.025, and 0.01, using the corresponding
  tabulated critical value. `normality_test` also accepts `significance_level`
  for its plotted Anderson-Darling p-value conclusion and pointwise intervals.
- The probability plot displays sorted observations at Benard median rank
  positions `(i - 0.3) / (n + 0.4)`, on a normal probability scale, with a
  fitted line based on the sample mean and standard deviation. For three or
  more observations, the curves show approximate 95% pointwise confidence
  intervals for quantiles of the fitted normal distribution (an asymptotic
  approximation that is less reliable for small samples). These are not
  prediction limits or a simultaneous band; points outside them alone do not
  prove non-normality. For five or more observations, the chart also shows the
  Anderson-Darling statistic and the approximate p-value from
  `statsmodels.stats.diagnostic.normal_ad`. Results may differ between
  implementations and methods.

## Roadmap

Potential future work, with no schedule or commitment:

- Extend hypothesis testing to additional groups and methods.
- Extend capability analysis to subgroups and confidence intervals.
- Improve charts with grouped or cost-weighted Pareto charts and multilevel
  groups.
- Expand validation and testing across supported Python versions.

## Development

```shell
python -m pip install -e ".[test]"
python -m pytest
```

License: [MIT](LICENSE).
