# Experimental Plan

**Status:** Draft — design decisions must be checked against the dataset before modelling.  
**Project:** Amnesia  
**Research title:** Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions

## 1. Research question

How do repeated credit decisions under selective outcome observation affect the representation and detection of high-risk borrowers across successive model-retraining cycles?

## 2. Core idea

A lender generally observes repayment outcomes for borrowers whose loans it approves. Outcomes for rejected applicants are not observed. If a model is repeatedly retrained using only observed outcomes, the training data may become increasingly selective.

This project will simulate that process using a public credit-risk dataset in which the true outcomes are available to the researcher. In the selective-feedback experiment, outcomes for simulated rejected applicants will be hidden from model training but retained for evaluation.

## 3. Candidate dataset

**UCI Default of Credit Card Clients**  
Dataset page: https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients  
Dataset ID: 350  
Citation: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

The dataset contains 30,000 records, 23 explanatory variables and a binary next-month default outcome.

### Important scope limitation

The records describe existing credit-card clients in Taiwan, not a full population of new loan applicants or actual rejected applications. We will use the dataset as a controlled proxy to simulate selective outcome observation. The study must not describe the simulated decisions as real bank loan approvals.

Before proceeding, we will inspect the file, variable definitions, target coding, missing values, class balance and feature leakage risks.

## 4. Proposed experiment

The following split is a **starting design**, subject to a dataset audit:

- 20% held out as a fixed evaluation set.
- 40% used as the initially labelled training set.
- The remaining 40% divided into four sequential simulated applicant cohorts.

All splits will be stratified by the default outcome where appropriate. A fixed random seed will be recorded. The evaluation set will never be used for model training, policy selection or calibration. Because this dataset is a static historical sample rather than a chronological application stream, the sequential cohorts will be created by a documented random partition. Their order represents simulated experiment cycles, not actual time periods.

For each simulation condition:

1. Train a model on the initial labelled set.
2. Score the next applicant cohort using predicted probability of default.
3. Apply an approval policy. The lowest predicted-risk applicants are approved.
4. In the selective-feedback condition, reveal outcomes only for approved applicants and add those observations to the training set.
5. In the full-outcome comparison, reveal all outcomes from that cohort and add all observations to the training set.
6. Retrain and repeat for the next cohort.
7. Evaluate both models on the same untouched evaluation set after each cycle.

We will initially compare approval rates of 60%, 75% and 90%. These are simulation settings, not claims about real-world approval rates.

## 5. Models

- Logistic regression.
- A tree-based model, initially Random Forest.

Preprocessing, feature encoding, class handling and hyperparameters will be documented and kept comparable across conditions.

## 6. Evaluation

Primary measures:

- **ROC-AUC:** ranking ability across default and non-default cases.
- **Brier score:** accuracy of predicted probabilities.
- **Calibration error:** difference between predicted and observed default rates, using a documented binning method.
- **Recall among high-risk cases:** to be operationalised before the main experiment (for example, defaults captured in the highest-scored risk group).

We will also track how the representation of pre-defined borrower groups changes in the observed training data. Group definitions must be set before interpreting the results and must be supported by the dataset.

## 7. Extensions

### Early-warning measure

Explore a candidate indicator combining:
- Changes in the representation of borrower groups in observed training data.
- Changes in calibration for those groups.

Test whether the indicator signals deterioration in full-population evaluation performance. The indicator and its thresholds must be defined and validated; no effectiveness claim will be made before testing.

### Mitigation

- **Inverse probability weighting (IPW):** evaluate weighting observations by the inverse of their probability of having an outcome observed. This requires every relevant applicant to have a non-zero probability of outcome observation. A purely deterministic approval threshold gives some applicants a zero probability, so a separate stochastic observation policy is needed for this extension.
- **Controlled outcome audit:** simulate revealing outcomes for a small, pre-specified sample of otherwise rejected applicants and test whether adding those labels improves later model performance. This is a simulation of an audit strategy, not a recommendation to issue loans without appropriate real-world safeguards.

These extensions are secondary to completing and validating the core experiment.

## 8. Reproducibility

Record:
- Dataset source, download date and citation.
- Data cleaning and feature definitions.
- Random seeds and split strategy.
- Model preprocessing and hyperparameters.
- Approval-policy settings.
- Metrics and uncertainty across repeated seeds.
- All deviations from this plan.

## 9. Limitations to report

- The dataset is historical and comes from existing credit-card clients in Taiwan.
- Simulated approval and outcome-observation policies are not actual lending decisions.
- Findings from this dataset may not generalise to other applicant populations, lenders or markets.
- Any subgroup analysis depends on the available features and pre-specified group definitions.

## 10. Immediate next steps

1. Set up the local Python environment.
2. Acquire and inspect the UCI dataset.
3. Audit the target, features, missingness, class balance and possible leakage.
4. Confirm or revise the proposed split and subgroup definitions.
5. Implement a baseline model before the retraining simulation.
