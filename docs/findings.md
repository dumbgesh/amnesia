# What We Found (Notes)

**Project:** Amnesia — Selective Feedback in AI Credit Decisions  
**Dataset:** UCI Default of Credit Card Clients (30,000 rows, 23 features, target `Y`)  
**Updated:** 21 Dec 2026

---

## Experiments we ran

1. **Baseline (`src/baseline.py`, `seed = 42`)**  
   Trained on 40% of the data (12,000 rows) and tested on a locked 20% test set (6,000 rows).
   - Logistic Regression: ROC-AUC `0.7104`, Brier `0.1463`, Top-20% recall `0.4793`
   - Random Forest: ROC-AUC `0.7579`, Brier `0.1392`, Top-20% recall `0.5011`

2. **First 4-cycle run (`src/simulate.py`, `seed = 42`)**  
   Tested 60%, 75%, and 90% approval over 4 cycles. Overall numbers barely moved (LR recall went from `0.4793` to `0.4680` at 60%, vs `0.4763` with full data), mostly because starting with 12,000 unbiased rows already gave the model a big head start.

3. **Subgroup & calibration check (`src/subgroup_analysis.py`, `seed = 42`, 60% approval)**  
   Even when overall AUC looked flat, looking closer showed clear shifts:
   - `low_limit` clients (`<= 50k`) shrank from `25.77%` of training data to `20.37%` (LR) and `22.33%` (RF). `high_limit` clients (`> 200k`) grew from `31.84%` to `36.96%` (LR) and `35.06%` (RF).
   - Calibration error (`ECE`) got worse under `selective_60` for RF (`0.0281` → `0.0317`, vs `0.0246` with full data) and LR (`0.0493` → `0.0507`, vs `0.0490`).
   - In LR, `high_limit` Top-20% recall dropped (`0.2693` → `0.2322` vs `0.2632` full).

4. **Smaller start + 5 seeds (`src/small_init_experiment.py`, seeds `42`–`46`, 10% init = 3,000 rows, 7 cycles)**  
   When the model started with less data and selective cycles took over:
   - **Logistic Regression** got worse every cycle under `selective_60`: Brier rose (`0.1471` → `0.1543`) and Top-20% recall dropped (`0.4740` → `0.4493`, 3.15 points behind `full`'s `0.4808`).
   - **Random Forest** kept similar AUC (`0.7609` vs `0.7603`), but lagged on Brier (`0.1420` vs `0.1390`) and recall (`0.4924` vs `0.4999`).

5. **Random audits (`src/mitigation_audit.py`, seeds `42`–`46`, 5% and 10% of rejected rows)**  
   - **Logistic Regression:** Revealing 5% or 10% of rejected outcomes brought recall part-way back (`0.4493` → `0.4571` → `0.4597`) and lowered Brier error (`0.1543` → `0.1524` → `0.1512`), closing about a third of the gap.
   - **Random Forest:** Brier nudged down slightly (`0.1420` → `0.1414` at 10%), while recall stayed around `0.490–0.494`.

6. **Observed-only illusion, early-warning score, & IPW (`src/paper_experiments.py`, seeds `42`–`46`)**  
   - **Dashboard illusion (LR, `selective_60`):** On the approved 60% of the test set, `obs_auc` *went up* (`0.5180` → `0.5559`) and `obs_brier` *improved* (`0.1157` → `0.1135`). Meanwhile on the full test set, `full_brier` got worse (`0.1471` → `0.1543`) and `full_recall20` dropped (`0.4740` → `0.4493`).
   - **Early-warning score (`rep_shift + ece_shift`):** Stayed around `0.01` with full data (`0.0112` LR, `0.0102` RF), but jumped ~8–10× higher under `selective_60` (`0.1082` LR, `0.0831` RF).
   - **Weighted audits (`ipw_10`, 10% audit weighted `10x`):** In LR, `ipw_10` brought `full_recall20` back to `0.4779` (close to `full`'s `0.4808`) and `full_brier` to `0.1465` (close to `full`'s `0.1459`). RF didn't improve on recall (`0.4874` vs `0.4907`).

---

## Main takeaways

- An AI can look healthier on approved-only numbers while quietly losing accuracy on the full population.
- Riskier groups (`low_limit`) slowly disappear from the training data even when overall AUC looks fine.
- When the starting training set is small, LR steadily loses recall—and **weighting** a 10% rejected audit (`10x` IPW) fixes most of that drop.

---

## Limitations

- **Proxy data:** UCI records are existing credit-card clients in Taiwan, not real rejected bank loans.
- **Random cohorts:** Cohorts were split randomly, not across real calendar time.
- **Simple approval rule:** Deterministic lowest-risk `60%`/`75%`/`90%` approval (plus uniform 10% exploration for IPW) is simpler than real bank rules.
