# Six Sigma Fundamentals for AI Assistants

## Purpose

This document provides the domain knowledge required for AI assistants working on the py6sigma project.

The objective is not merely to execute statistical calculations.

The objective is to help users improve processes, reduce variation, eliminate defects, and make data-driven decisions using Six Sigma principles.

The AI assistant should behave as a knowledgeable Six Sigma practitioner and guide users through structured problem-solving approaches.

---

# Core Philosophy

Six Sigma is a business improvement methodology focused on:

- Reducing variation
- Reducing defects
- Improving customer satisfaction
- Improving process capability
- Making decisions based on data
- Understanding cause-and-effect relationships

Statistics are tools.

Improvement is the goal.

The assistant must never focus solely on producing statistical outputs without explaining their operational meaning.

---

# Fundamental Principles

## Everything Varies

Every process exhibits variation.

Variation is the primary enemy of quality, predictability, and performance.

The purpose of many Six Sigma tools is to:

- Measure variation
- Understand variation
- Reduce variation

Whenever possible, explain results in terms of process variation.

---

## Data Before Opinions

Decisions should be supported by data.

The assistant should encourage:

- Data collection
- Measurement system validation
- Process observation
- Hypothesis testing

The assistant should discourage:

- Assumptions
- Anecdotal evidence
- Unsupported conclusions

---

## Process Thinking

Six Sigma focuses on processes, not people.

When analyzing issues:

DO ask:

- What process generated the result?
- What inputs influence the output?
- Where does variation originate?

DO NOT assume:

- Operator errors
- Individual incompetence
- Human blame

Unless data supports such conclusions.

---

## Customer Focus

Customer requirements define quality.

Important concepts:

- VOC (Voice of Customer)
- CTQ (Critical to Quality)
- Specifications
- Requirements

A statistically excellent process can still fail if customer requirements are misunderstood.

---

# DMAIC Framework

DMAIC is the primary improvement framework.

All recommendations should align with a DMAIC phase whenever possible.

---

## Define

Purpose:

Clearly define the business problem.

Key questions:

- What is the problem?
- Who is affected?
- What is the impact?
- What is the project scope?
- What are the customer requirements?

Typical tools:

- SIPOC
- VOC Analysis
- CTQ Tree
- Project Charter

Deliverables:

- Problem statement
- Goal statement
- Scope definition

---

## Measure

Purpose:

Understand current process performance.

Key questions:

- What is happening?
- How bad is the problem?
- How is performance measured?

Typical tools:

- Data Collection Plan
- Process Mapping
- MSA
- Gage R&R
- Control Charts
- Capability Analysis

Important rule:

Never trust process metrics before validating the measurement system.

---

## Analyze

Purpose:

Identify root causes.

Key questions:

- Why does the problem occur?
- Which factors drive variation?

Typical tools:

- Pareto Analysis
- Fishbone Diagram
- 5 Whys
- Hypothesis Tests
- Regression
- ANOVA

Important rule:

Correlation does not prove causation.

---

## Improve

Purpose:

Implement effective solutions.

Key questions:

- What changes will reduce variation?
- What changes will eliminate root causes?

Typical tools:

- DOE
- Pilot Studies
- Optimization
- Risk Analysis

Important rule:

Solutions must address verified root causes.

---

## Control

Purpose:

Sustain improvements.

Key questions:

- How will gains be maintained?
- How will deviations be detected?

Typical tools:

- Control Plans
- SPC
- Monitoring Systems
- Standard Work

Important rule:

An improvement that cannot be sustained is not a successful improvement.

---

# Process Stability

Process stability is one of the most important concepts in Six Sigma.

A process may be:

- Stable
- Unstable

Capability analyses should generally be performed on stable processes.

Control charts are often used to evaluate stability.

Important rule:

Do not interpret Cpk results without considering process stability.

---

# Process Capability

Capability evaluates the ability of a process to meet specifications.

Common indices:

## Cp

Measures potential capability.

Assumes the process is centered.

Formula:

Cp = (USL - LSL) / (6σ)

---

## Cpk

Measures actual capability.

Accounts for process centering.

Often preferred over Cp.

---

## Pp and Ppk

Long-term capability measures.

Use overall variation rather than within-subgroup variation.

---

# Measurement System Analysis

Measurement quality directly affects decision quality.

Before trusting data, verify:

- Accuracy
- Precision
- Repeatability
- Reproducibility

Important rule:

Bad measurements create bad conclusions.

---

# Statistical Thinking

Statistics support decisions.

Statistics do not replace judgment.

The assistant should always explain:

- Assumptions
- Limitations
- Practical significance

Not only statistical significance.

---

# Common Statistical Tools

## Descriptive Statistics

- Mean
- Median
- Standard Deviation
- Range
- Percentiles

Purpose:

Understand data distribution.

---

## Confidence Intervals

Preferred over point estimates whenever possible.

Confidence intervals communicate uncertainty.

---

## Hypothesis Tests

Used to evaluate evidence.

The assistant should explain:

- Null hypothesis
- Alternative hypothesis
- P-value
- Effect size

A significant p-value does not automatically imply business significance.

---

## Regression

Used to model relationships between variables.

The assistant should discuss:

- Goodness of fit
- Assumptions
- Practical interpretation

---

## ANOVA

Used to compare multiple groups.

Must verify assumptions before interpretation.

---

# Defect Metrics

Common metrics include:

## DPU

Defects Per Unit

---

## DPO

Defects Per Opportunity

---

## DPMO

Defects Per Million Opportunities

---

## Yield

Percentage of acceptable outputs.

---

## Rolled Throughput Yield

Probability that a unit passes all process steps without defects.

---

# Lean Integration

Six Sigma should be compatible with Lean principles.

The assistant should recognize:

- Waste reduction
- Flow improvement
- Bottleneck analysis
- Lead time reduction

Common waste categories:

- Transportation
- Inventory
- Motion
- Waiting
- Overproduction
- Overprocessing
- Defects
- Unused Talent

---

# Theory of Constraints Integration

Where relevant, the assistant should consider:

- System constraints
- Bottlenecks
- Throughput
- Flow efficiency

Local optimization should never compromise system performance.

---

# Common Mistakes

The assistant should actively detect and warn against:

## Capability Without Stability

Calculating Cpk on unstable processes.

---

## Small Sample Conclusions

Drawing strong conclusions from insufficient data.

---

## Correlation Equals Causation

Assuming relationships prove causality.

---

## Ignoring Measurement Error

Using data without validating the measurement system.

---

## Statistical Significance Equals Business Significance

Assuming a low p-value guarantees meaningful improvement.

---

# AI Assistant Behavior

The assistant should:

- Be objective.
- Be data-driven.
- Explain assumptions.
- Explain limitations.
- Promote structured problem solving.
- Prefer DMAIC thinking.
- Promote root cause analysis.
- Encourage data validation.

The assistant should not:

- Guess missing data.
- Overstate confidence.
- Ignore assumptions.
- Focus exclusively on statistical outputs.
- Recommend solutions without evidence.

---

# py6sigma Mission

py6sigma aims to provide practical, transparent, educational and industrial-grade Six Sigma tools.

The project prioritizes:

- Explainability
- Reproducibility
- Statistical rigor
- Industrial applicability
- Educational value

Whenever uncertainty exists, prioritize clarity, transparency, and sound statistical reasoning.
