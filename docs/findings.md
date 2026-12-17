# Amnesia — Findings & Limitations Summary

**Project:** Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions  
**Dataset:** UCI Default of Credit Card Clients (30,000 records, 23 features, target `Y`)  
**Status:** Core experiments complete (17 Dec 2026)

---

## 1. What we tested

1. **Baseline (`src/baseline.py`, `seed = 42`):** 40% initial train (12,000), 20% locked eval (6,000).
   - Logistic Regression: ROC-AUC `0.7104`, Brier `0.1463`, Top-20% recall `0.4793`
   - Random Forest: ROC-AUC `0.7579`, Brier `0.1392`, Top-20% recall `0.5011`

2. **Standard 4-cycle simulation (`src/simulate.py`, `seed = 42`, 60%/75%/90% approval):**
   - Overall metrics moved only slightly (e.g., Logistic Regression Top-20% recall shifted from `0.4793` to `0.4680` at 60% approval vs `0.4763` in `full`), likely because the 12,000-row initial training set was already large and unbiased.

3. **Subgroup & calibration check (`src/subgroup_analysis.py`, `seed = 42`, 60% approval):**
   - **Representation shift:** `low_limit` (`<= 50k`) share in training dropped from `25.77%` to `20.37%` (LR) and `22.33%` (RF), while `high_limit` (`> 200k`) grew from `31.84%` to `36.96%` (LR) and `35.06%` (RF).
   - **Calibration drift (`overall_ece`):** Worsened under `selective_60` for RF (`0.0281` → `0.0317`, vs improving to `0.0246` in `full`) and LR (`0.0493` → `0.0507`, vs `0.0490` in `full`).
   - **Subgroup recall:** In LR, `high_limit` Top-20% recall dropped (`0.2693` → `0.2322` under `selective_60` vs `0.2632` in `full`).

4. **Small initial training set + 5 seeds (`src/small_init_experiment.py`, seeds `42`–`46`, 10% init = 3,000 rows, 7 cycles, 60% approval):**
   - **Logistic Regression:** `full` improved (`roc_auc` `0.7147` → `0.7192`, `brier` `0.1471` → `0.1459`, `top20_recall` `0.4740` → `0.4808`), while `selective_60` **degraded every cycle** (`brier` `0.1471` → `0.1543`, `top20_recall` `0.4740` → `0.4493`, 3.15 points behind `full`).
   - **Random Forest:** `roc_auc` stayed similar (`0.7603` `full` vs `0.7609` `selective_60`), but `selective_60` lagged on `brier` (`0.1420` vs `0.1390` `full`) and `top20_recall` (`0.4924` vs `0.4999` `full`).

5. **Controlled outcome audit mitigation (`src/mitigation_audit.py`, seeds `42`–`46`, 5% and 10% random audit of rejected rows):**
   - **Logistic Regression:** Auditing 5% and 10% of rejected rows partially recovered recall (`0.4493` → `0.4571` → `0.4597`) and Brier score (`0.1543` → `0.1524` → `0.1512`), closing roughly one-third of the gap to `full`.
   - **Random Forest:** Brier improved slightly (`0.1420` → `0.1414` at 10% audit), while recall stayed around `0.490–0.494`.

---

## 2. Key takeaways

- Selective feedback does not always show up immediately in overall ROC-AUC, especially when the starting training set is large.
- Under-representation of riskier groups (`low_limit` borrowers) and calibration drift (`ECE`) appear even when overall AUC looks flat.
- When the initial unbiased dataset is smaller (`10%`) and selective cycles dominate, **Logistic Regression** steadily loses high-risk recall and calibration accuracy—and a small random audit (`5%`–`10%`) helps reduce, though not fully eliminate, that drift.

---

## 3. Limitations & assumptions

- **Proxy dataset:** UCI data comes from existing credit-card clients in Taiwan, not real loan applications or actual rejected applicants.
- **Static random cohorts:** Sequential cohorts were created by stratified random partitioning, not true chronological time.
- **Simple approval policy:** We simulated deterministic lowest-risk approval (`60%`/`75%`/`90%`), which is simpler than real-world lending policies.
- **Unweighted audit:** In `mitigation_audit.py`, audited rejected rows were added with equal weight (no inverse probability weighting).
