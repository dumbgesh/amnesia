# Amnesia — Findings & Limitations

**Project:** Algorithmic Blinding: The Hidden Risk of Selective Feedback in AI-Driven Credit Decisions  
**Dataset:** UCI Default of Credit Card Clients (30,000 records, 23 features, target `Y`)  
**Status:** All core & paper experiments complete (21 Dec 2026)

---

## 1. What we ran and what we saw

1. **Baseline (`src/baseline.py`, `seed = 42`)**  
   We trained on 40% of the data (12,000 rows) and tested on a locked 20% evaluation set (6,000 rows).
   - **Logistic Regression:** ROC-AUC `0.7104`, Brier `0.1463`, Top-20% recall `0.4793`
   - **Random Forest:** ROC-AUC `0.7579`, Brier `0.1392`, Top-20% recall `0.5011`

2. **First 4-cycle simulation (`src/simulate.py`, `seed = 42`)**  
   We tested 60%, 75%, and 90% approval rates over 4 cycles. Overall metrics barely moved (for example, Logistic Regression Top-20% recall went from `0.4793` to `0.4680` at 60% approval, vs `0.4763` with full outcomes). Because the starting training set was already large and unbiased (12,000 rows), 4 selective cycles only diluted it slowly.

3. **Subgroup & calibration check (`src/subgroup_analysis.py`, `seed = 42`, 60% approval)**  
   Even when overall AUC looked flat, looking closer showed clear shifts:
   - `low_limit` borrowers (`<= 50k`) shrank from `25.77%` of the training data down to `20.37%` (LR) and `22.33%` (RF), while `high_limit` borrowers (`> 200k`) grew from `31.84%` to `36.96%` (LR) and `35.06%` (RF).
   - Overall calibration error (`ECE`) got worse under `selective_60` for Random Forest (`0.0281` → `0.0317`, vs improving to `0.0246` with full outcomes) and Logistic Regression (`0.0493` → `0.0507`, vs `0.0490`).
   - In LR, `high_limit` Top-20% recall dropped (`0.2693` → `0.2322` under `selective_60` vs `0.2632` with full outcomes).

4. **Smaller starting set + 5 seeds (`src/small_init_experiment.py`, seeds `42`–`46`, 10% init = 3,000 rows, 7 cycles)**  
   When the starting model had less unbiased data and selective cycles made up most of the training pool:
   - **Logistic Regression** got steadily worse every cycle under `selective_60`: Brier error climbed (`0.1471` → `0.1543`) and Top-20% recall dropped (`0.4740` → `0.4493`), ending `3.15` points behind `full` (`0.4808`).
   - **Random Forest** kept similar ranking (`0.7609` vs `0.7603` AUC), but still lagged behind `full` on Brier (`0.1420` vs `0.1390`) and Top-20% recall (`0.4924` vs `0.4999`).

5. **Controlled outcome audit (`src/mitigation_audit.py`, seeds `42`–`46`, 5% and 10% random audit of rejected rows)**  
   - **Logistic Regression:** Randomly revealing 5% or 10% of rejected outcomes partially recovered recall (`0.4493` → `0.4571` → `0.4597`) and Brier score (`0.1543` → `0.1524` → `0.1512`), closing about one-third of the gap to `full`.
   - **Random Forest:** Brier improved slightly (`0.1420` → `0.1414` at 10% audit), while recall stayed around `0.490–0.494`.

6. **Observed-only illusion, early-warning score, & IPW (`src/paper_experiments.py`, seeds `42`–`46`, 10% init, 7 cycles)**  
   - **Observed-only vs. full population (LR, `selective_60`):** On the approved 60% of the eval set, `obs_auc` *rose* (`0.5180` → `0.5559`) and `obs_brier` *improved* (`0.1157` → `0.1135`), making the model look healthier. Meanwhile on the full eval set, `full_brier` worsened (`0.1471` → `0.1543`) and `full_recall20` dropped (`0.4740` → `0.4493`).
   - **Early-warning score (`rep_shift + ece_shift`):** Stayed near `0.01` in `full` (`0.0112` LR, `0.0102` RF), but jumped ~8–10× higher under `selective_60` (`0.1082` LR, `0.0831` RF) even while `full_auc` stayed flat.
   - **Inverse Probability Weighting (`ipw_10`, 10% rejected audit weighted `10x`):** In LR, `ipw_10` recovered `full_recall20` to `0.4779` (near `full`'s `0.4808`) and `full_brier` to `0.1465` (near `full`'s `0.1459`). In RF, `ipw_10` did not improve recall (`0.4874` vs `0.4907` in `selective_60`).

---

## 2. Main takeaways

- Overall ROC-AUC can look stable even while riskier borrower groups (`low_limit`) are pushed out of the training data and calibration drifts.
- When the starting training set is small (`10%`) and selective cycles dominate, Logistic Regression loses both high-risk recall and probability accuracy every cycle.
- Auditing a small random sample (`5%`–`10%`) of rejected cases helps slow the drift, and **weighting those audited cases (`ipw_10`)** recovers most of the lost recall and calibration in Logistic Regression.
- Models can *look* like they are improving on approved-only data (`obs_auc`, `obs_brier`) while quietly degrading on the full applicant population.

---

## 3. Limitations to keep in mind

- **Proxy data:** The UCI dataset contains existing credit-card clients in Taiwan, not real rejected loan applications.
- **Simulated cohorts:** Cohorts were split randomly (stratified), not across real calendar time.
- **Simple approval rule:** We approved the lowest-risk `60%`/`75%`/`90%` deterministically (and used a uniform 10% exploration rate for IPW), which is simpler than real bank policies.
