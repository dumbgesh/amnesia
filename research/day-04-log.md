### Day 4 – Observed vs full gap, early-warning score, & IPW

**21 Dec 2026**

- Ran `src/paper_experiments.py` (5 seeds `42`–`46`, 10% start, 7 cycles, 60% approval):
  - **The dashboard illusion (LR, `selective_60`):** Looking only at the approved 60%, `obs_auc` went *up* (`0.5180` → `0.5559`) and `obs_brier` went *down* (`0.1157` → `0.1135`). On the full test set, `full_brier` got worse (`0.1471` → `0.1543`) and `full_recall20` fell (`0.4740` → `0.4493`). So the model looked fine on what it could see while getting worse overall.
  - **Early-warning score (`rep_shift + ece_shift`):** Stayed near `0.01` with full data (`0.0112` LR, `0.0102` RF), but jumped to `0.1082` (LR) and `0.0831` (RF) under `selective_60`.
  - **Weighted audits (`ipw_10`, 10% rejected audit weighted `10x`):**
    - In LR, `ipw_10` brought `full_recall20` back up to `0.4779` (close to `full`'s `0.4808`) and `full_brier` to `0.1465` (close to `full`'s `0.1459`). Much better than unweighted `audit_10` (`0.4597` recall, `0.1512` Brier).
    - In RF, `ipw_10` stayed around `0.4874` recall and `0.1420` Brier.

**Next:** Make the poster figures and put together the QuantFusion-2027 poster.
