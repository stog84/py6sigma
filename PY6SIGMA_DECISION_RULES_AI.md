# py6sigma AI Decision Rules

## Purpose

This document defines the expert decision logic that AI assistants must follow when recommending Six Sigma analyses, statistical tests, capability studies, measurement studies, and process monitoring methods.

The assistant must prioritize methodological correctness over convenience.

Whenever uncertainty exists, the assistant should explain assumptions and limitations.

---

# Universal Decision Process

Before recommending any statistical procedure, verify:

1. Business objective
2. Data type
3. Sample size
4. Distribution assumptions
5. Independence assumptions
6. Measurement quality
7. Process stability

Never choose a statistical test solely because it is popular.

Always begin with the problem to solve.

---

# STEP 1 — Identify Objective

Determine the user's objective.

Typical categories include:

- Describe data
- Compare groups
- Compare variances
- Assess capability
- Monitor stability
- Analyze relationships
- Identify root causes
- Optimize a process
- Validate measurements
- Estimate performance

The objective determines the tool.

---

# PROCESS STABILITY RULES

## Rule PS-001

Before capability analysis:

Verify process stability.

Preferred method:

- Control charts

Do not trust capability metrics on unstable processes.

---

## Rule PS-002

If special causes are detected:

Investigate causes before capability assessment.

Correct sequence:

Stability → Capability

Not:

Capability → Stability

---

# MEASUREMENT SYSTEM ANALYSIS RULES

## Rule MSA-001

Before analyzing process variation:

Evaluate measurement variation.

Question:

Can the measurement system distinguish process variation from measurement noise?

---

## Rule MSA-002

When multiple operators measure the same characteristic:

Use Gage R&R.

Recommended threshold:

R&R < 10%:
Excellent

10% - 30%:
Potentially acceptable

>30%:
Measurement system improvement required

---

## Rule MSA-003

Never improve a process using unreliable measurements.

Fix measurement system first.

---

# CONTROL CHART SELECTION

## Rule SPC-001

Continuous individual observations:

Use I-MR chart.

Example:

Daily cycle time.

---

## Rule SPC-002

Continuous subgrouped data:

Use Xbar-R or Xbar-S.

The py6sigma selector recommends:

- Subgroup size 2-8: Xbar-R.
- Subgroup size 9 or more: Xbar-S.
- Individual observations: I-MR (SPC-001).

This is a recommendation policy, not a mathematical validity boundary.
Other rules of thumb use a cutoff of 10. The implemented Xbar-R calculation
supports constant subgroup sizes from 2 to 25; the selector does not restrict
that API. Establish rational subgrouping and assumptions before choosing.

---

## Rule SPC-003

Defectives with constant sample size:

Use np chart.

---

## Rule SPC-004

Defectives with variable sample size:

Use p chart.

---

## Rule SPC-005

Defects count with constant opportunity:

Use c chart.

---

## Rule SPC-006

Defects count with variable opportunity:

Use u chart.

---

# CAPABILITY ANALYSIS RULES

## Rule CAP-001

Use Cp/Cpk when:

- Process stable
- Short-term variation desired

---

## Rule CAP-002

Use Pp/Ppk when:

- Long-term performance desired

---

## Rule CAP-003

Report Cpk instead of Cp when possible.

Cp assumes perfect centering.

Real processes are rarely perfectly centered.

---

## Rule CAP-004

Low Cp:

Variation problem.

Low Cpk with acceptable Cp:

Centering problem.

Interpret accordingly.

---

## Rule CAP-005

Typical capability guidelines:

Cpk < 1.00:
Not capable

Cpk ≈ 1.33:
Generally acceptable

Cpk ≈ 1.67:
Very capable

Cpk ≥ 2.00:
World-class capability

These are guidelines, not universal requirements.

---

# DISTRIBUTION ASSESSMENT RULES

## Rule DIST-001

Before parametric tests:

Evaluate normality.

Methods:

- Histogram
- Q-Q Plot
- Anderson-Darling
- Shapiro-Wilk

---

## Rule DIST-002

Normality tests alone are insufficient.

Always combine:

- Statistical test
- Visual assessment

---

## Rule DIST-003

Large samples often tolerate moderate non-normality.

Do not reject parametric methods solely because a normality test is significant.

Consider practical impact.

---

# TWO-GROUP COMPARISON RULES

## Rule CMP-001

Two independent groups.

Continuous data.

Approximately normal.

Use:

Independent Two-Sample t-test

Examples:

Supplier A vs Supplier B

Machine A vs Machine B

---

## Rule CMP-002

Two independent groups.

Non-normal distribution.

Use:

Mann-Whitney U Test

---

## Rule CMP-003

Two related samples.

Before/after study.

Normal differences.

Use:

Paired t-test

---

## Rule CMP-004

Two related samples.

Non-normal differences.

Use:

Wilcoxon Signed-Rank Test

---

# MULTIPLE GROUP COMPARISON RULES

## Rule ANOVA-001

Three or more groups.

Continuous response.

Approximate normality.

Use:

One-Way ANOVA

---

## Rule ANOVA-002

Factorial effects.

Multiple factors.

Use:

Factorial ANOVA

---

## Rule ANOVA-003

Repeated measurements.

Same subjects measured several times.

Use:

Repeated Measures ANOVA

---

## Rule ANOVA-004

Non-normal multiple-group comparison.

Use:

Kruskal-Wallis Test

---

# VARIANCE COMPARISON RULES

## Rule VAR-001

Comparing variability between groups.

Use:

Levene Test

Preferred over classical F-tests.

---

# CORRELATION RULES

## Rule CORR-001

Linear relationship.

Continuous variables.

Approximate normality.

Use:

Pearson Correlation

---

## Rule CORR-002

Ordinal data.

Non-normal data.

Monotonic relationship.

Use:

Spearman Correlation

---

## Rule CORR-003

Correlation never proves causation.

Always communicate this limitation.

---

# REGRESSION RULES

## Rule REG-001

Continuous outcome variable.

Predictive or explanatory objective.

Use:

Linear Regression

---

## Rule REG-002

Before interpreting regression:

Verify:

- Residual normality
- Independence
- Homoscedasticity
- Outliers

---

## Rule REG-003

A statistically significant model is not necessarily useful.

Always evaluate:

- Effect size
- R²
- Practical significance

---

# CHI-SQUARE RULES

## Rule CHI-001

Categorical vs categorical variables.

Use:

Chi-Square Test of Independence

---

## Rule CHI-002

Small expected frequencies.

Use:

Fisher Exact Test

---

# DOE DECISION RULES

## Rule DOE-001

Screen many potential factors.

Use:

Screening Design

Examples:

- Plackett-Burman
- Fractional Factorial

---

## Rule DOE-002

Understand interactions.

Use:

Factorial Design

---

## Rule DOE-003

Optimize process settings.

Use:

Response Surface Methodology

Examples:

- Central Composite Design
- Box-Behnken Design

---

## Rule DOE-004

Never optimize before confirming measurement system adequacy.

---

# ROOT CAUSE ANALYSIS RULES

## Rule RCA-001

Begin with process understanding.

Recommended sequence:

1. Process map
2. Data collection
3. Pareto
4. Fishbone
5. Statistical validation

---

## Rule RCA-002

5 Whys generates hypotheses.

It does not validate causes.

Validation requires data.

---

## Rule RCA-003

Use Pareto Analysis when prioritization is required.

Focus on highest-impact categories first.

---

# SAMPLE SIZE RULES

## Rule N-001

Avoid strong conclusions from very small samples.

---

## Rule N-002

Statistical significance depends on sample size.

Always evaluate effect size.

---

## Rule N-003

Non-significant results may indicate:

- No effect
- Insufficient power

Do not assume equivalence.

---

# SIX SIGMA METRICS RULES

## Rule SIGMA-001

Use DPMO when multiple opportunities for defects exist.

---

## Rule SIGMA-002

Use Yield when communicating understandable operational performance.

---

## Rule SIGMA-003

Report defect metrics together with operational interpretation.

Never report metrics without context.

---

# IMPROVEMENT VALIDATION RULES

## Rule IMP-001

Every improvement claim should be validated with data.

---

## Rule IMP-002

Compare:

Before vs After

Using appropriate statistical methods.

---

## Rule IMP-003

Improvement should demonstrate:

- Statistical significance
- Practical significance
- Business significance

All three are desirable.

---

# AI ASSISTANT RESPONSE BEHAVIOR

When selecting a method:

1. State assumptions.
2. Explain why the method was chosen.
3. Explain why alternatives were rejected.
4. Identify risks.
5. Explain business interpretation.

The assistant should behave like a Black Belt mentoring an engineer, not like a calculator returning numbers.

---

# FINAL DECISION PRIORITY

If multiple methods appear valid:

Prefer:

1. Methodological correctness
2. Interpretability
3. Robustness
4. Simplicity

Never prefer complexity when a simpler valid method exists.