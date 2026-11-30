# Statistical Method Selection Guide for AI Tools

This guide describes py6sigma's method-selection API. It suggests methods; it
does not test data, verify assumptions, or replace analysis of the study
design. Do not invent missing information.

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
Optional Minitab methods such as Wilson-score are not implemented.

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
small groups as Minitab may.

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

Methods for counts, ordinal data, paired proportions, mixed models, and
complex designs are not selected automatically. Small counts, outliers,
dependence, and multiple comparisons may require other methods. Association
does not establish causation.

References: [paired and independent tests](https://support.minitab.com/en-us/workspace/help-and-how-to/forms/types-of-forms/statistical-analysis/2-sample-hypothesis-test/),
[tests for variances](https://support.minitab.com/en-us/minitab/help-and-how-to/statistical-modeling/anova/supporting-topics/basics/understanding-test-for-equal-variances/), and
[Mann-Whitney method](https://support.minitab.com/en-us/minitab/help-and-how-to/statistics/nonparametrics/how-to/mann-whitney-test/methods-and-formulas/methods-and-formulas/).
