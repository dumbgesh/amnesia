# Research Log — Day 1

**Date:** 13 December 2026  
**Project:** Amnesia  
**Focus:** Repository and environment setup; confirm the dataset and experiment design.

## Decisions and working assumptions

- Work will be done independently for now.
- Code and analysis will be developed in Visual Studio Code.
- GitHub repository: https://github.com/dumbgesh/amnesia
- Candidate dataset: UCI Default of Credit Card Clients (dataset ID 350).
- The dataset is a proxy for a selective-outcome-observation simulation, not a direct record of rejected loan applicants.
- The core comparison will be selective outcome observation versus a full-outcome training benchmark, evaluated on the same untouched test set.

## Planned work for today

- [ ] Clone/open the repository locally in VS Code.
- [ ] Check Python and Git installations.
- [ ] Create and activate a virtual environment.
- [ ] Install project dependencies.
- [ ] Download and inspect the dataset.
- [ ] Record the dataset citation and a data-quality audit.
- [ ] Review the draft experiment plan before writing model code.

## Notes

- Confirmed the existing public repository and preserved the submitted abstract.
- Added a draft experiment plan, dataset citation and handling notes, Python dependencies, and a first dataset-audit script.
- Updated `.gitignore` so local datasets and generated outputs are not committed.
- The local VS Code environment and dataset audit have not yet been run.
- No modelling results have been generated yet. All methods and split proportions in the experiment plan are provisional until the dataset audit is complete.
- The selected UCI data are a static historical sample; the sequential cohorts will be simulated by random partition, not treated as genuinely chronological applicant cohorts.

## End-of-day summary

_To be completed after today's work._
