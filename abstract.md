
# Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions

## 1. Purpose of the Study

This research explores how repeated AI-driven credit decisions can affect a model's ability to recognise rare, high-risk borrowers. It focuses on a potential problem: a credit-risk model may continue to show good performance on the data it observes while becoming less reliable across the wider population of loan applicants.

## 2. Background and Context

Financial institutions increasingly rely on machine learning models to assess loan applications and predict the likelihood of default. However, these models face a limitation when they are retrained using the outcomes of their previous decisions.

When a loan is approved, the lender can eventually observe whether the borrower repays or defaults. When an application is rejected, the lender usually has no way of knowing what the applicant's repayment behaviour would have been.

This creates a problem known as **selective labels** or **selective outcome observation**. As models are repeatedly retrained on data from approved applicants, they may gradually lose information about groups that were previously rejected. This can reinforce existing blind spots and make certain high-risk borrower profiles harder to identify.

## 3. Methodology

The research will use a mathematical simulation based on a publicly available credit-risk dataset.

Multiple retraining cycles will be created, with the repayment outcomes of rejected applicants hidden from the model during training. Different loan approval thresholds will be tested to understand how repeated selection affects the training data and the model's predictive reliability.

Logistic regression and tree-based models will be evaluated using:

- ROC-AUC
- Brier score
- Calibration error
- Recall among the highest-risk applicants

Their performance on the selectively observed data will be compared with their performance on the full dataset, where all outcomes will be retained for evaluation.

The research will also explore an early-warning measure that combines changes in applicant representation with shifts in prediction calibration.

Potential ways to reduce the problem, including inverse probability weighting and controlled outcome-audit strategies, will also be examined.

## 4. Key Findings

The study is expected to show under what conditions repeated selective feedback can create a gap between a model's reported performance and its ability to identify high-risk applicants across the full population.

It will examine whether overall performance measures can remain stable even as the detection and calibration of less-represented borrower profiles deteriorate.

The effectiveness of the proposed early-warning measure and mitigation methods will also be assessed.

## 5. Future Research

The findings could provide a starting point for studying similar feedback problems in fraud detection, insurance underwriting and other automated decision-making systems.

Further research could use real-world institutional data to examine how these effects develop outside controlled simulations and how financial institutions can monitor them over time.
