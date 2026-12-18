### Day 3 – Baseline, simulation, & mitigation runs

**17 Dec 2026**

- Ran the Cycle 0 baseline (`src/baseline.py`, `seed = 42`, 40% train / 20% eval):
  - Logistic Regression: ROC-AUC `0.7104`, Brier `0.1463`, Top-20% recall `0.4793`.
  - Random Forest: ROC-AUC `0.7579`, Brier `0.1392`, Top-20% recall `0.5011`.
- Ran the 4-cycle simulation (`src/simulate.py`, `seed = 42`):
  - Overall numbers barely moved (LR Top-20% recall went from `0.4793` → `0.4680` at 60% approval, RF stayed flat around `0.500–0.507`).
  - Probably because starting with 12,000 unbiased rows already gives the model a strong base.

**Digging deeper (same day):**

- **Subgroup & calibration check (`src/subgroup_analysis.py`):**
  - Under 60% approval, low-limit borrowers (`<= 50k`) shrank from `25.77%` of the training set to `20.37%` (LR) and `22.33%` (RF), while high-limit borrowers grew (`31.84%` → `36.96%` LR / `35.06%` RF).
  - Calibration error (`ECE`) got worse under `selective_60` for RF (`0.0281` → `0.0317`) and LR (`0.0493` → `0.0507`).
- **Smaller start + 5 seeds (`src/small_init_experiment.py`, seeds `42`–`46`, 10% init, 7 cycles):**
  - When selective cycles dominate, Logistic Regression got worse every cycle: Brier rose (`0.1471` → `0.1543`) and Top-20% recall dropped (`0.4740` → `0.4493`, vs `0.4808` with full outcomes).
  - Random Forest kept similar AUC (`0.7609` vs `0.7603`), but lagged on Brier (`0.1420` vs `0.1390`) and recall (`0.4924` vs `0.4999`).
- **Controlled outcome audit (`src/mitigation_audit.py`, 5% and 10% random audit of rejected rows):**
  - In LR, auditing 10% of rejected rows recovered about a third of the gap (`0.4493` → `0.4597` recall; `0.1543` → `0.1512` Brier). RF Brier improved slightly (`0.1420` → `0.1414`).

**Next:** Write up the findings in `docs/findings.md` and `docs/findings-business.md`, then check the observed-only vs full-population evaluation gap.
