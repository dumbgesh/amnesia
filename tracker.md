# Amnesia — Project Tracker

## Done
- [x] Dataset audit & undocumented-code investigation (`src/audit_dataset.py`, `docs/dataset-audit.md`)
- [x] Feature & leakage check + preprocessing (`src/preprocess.py`)
- [x] Cycle 0 baseline models (`src/baseline.py`)
- [x] 4-cycle selective-feedback simulation (`src/simulate.py`)
- [x] Subgroup representation & calibration error (ECE) check (`src/subgroup_analysis.py`)
- [x] 5-seed small-initial-set experiment (`src/small_init_experiment.py`)
- [x] Controlled outcome audit mitigation (`src/mitigation_audit.py`)
- [x] Observed-only vs full-population gap, early-warning score, & IPW mitigation (`src/paper_experiments.py`)
- [x] Findings, limitations, research logs & learning guide (`docs/findings.md`, `docs/findings-business.md`, `research/day-01-log.md`–`day-04-log.md`, `learning.md`, `roadmap.md`)

## Left / Optional Next Steps
- [x] Poster figures & A1 poster for QuantFusion-2027 (`figures/`, `poster/amnesia_poster_A1.pdf`)
- [ ] Unit tests in `tests/` for preprocessing and metric helpers
- [ ] Final review of `abstract.md` against actual findings before submission
