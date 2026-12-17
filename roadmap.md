# Amnesia — Research Roadmap

**Target completion:** December 20, 2026, 5:00 PM  
**Status:** Core work completed ahead of schedule on December 17, 2026.

## Dec 16 — Done
- Checked features (`X1`–`X23`) for target leakage and availability at the simulated decision point.
- Built `src/preprocess.py` applying our `X3`/`X4` and `X6`–`X11` rules (`data/processed/clean_credit_data.csv`).

## Dec 17 — Done
- Trained Cycle 0 baseline models (`src/baseline.py`).
- Built and ran the 4-cycle selective-feedback simulation (`src/simulate.py`).
- Ran subgroup & calibration analysis (`src/subgroup_analysis.py`).
- Ran 5-seed small-init experiment (`src/small_init_experiment.py`).
- Tested controlled outcome audit mitigation (`src/mitigation_audit.py`).
- Documented findings & limitations in `docs/findings.md`, `research/day-03-log.md`, and `learning.md`.
