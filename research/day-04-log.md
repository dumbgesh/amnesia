### Day 4 – Observed vs full gap, early-warning score, & IPW

**21 Dec 2026**

- Built and ran `src/paper_experiments.py` (5 seeds `42`–`46`, 10% init, 7 cycles, 60% approval):
  - **Observed-only illusion (LR, `selective_60`):** On the approved 60% of the eval set, `obs_auc` went *up* (`0.5180` → `0.5559`) and `obs_brier` went *down* (`0.1157` → `0.1135`), making the model look healthier. On the full eval set, `full_brier` worsened (`0.1471` → `0.1543`) and `full_recall20` dropped (`0.4740` → `0.4493`).
  - **Early-warning score (`rep_shift + ece_shift`):** Stayed around `0.011` (LR) and `0.010` (RF) in `full`, but jumped to `0.1082` (LR) and `0.0831` (RF) under `selective_60` even though `full_auc` stayed flat.
  - **IPW mitigation (`ipw_10`, 10% rejected audit weighted by `10x`):**
    - In LR, `ipw_10` brought `full_recall20` back to `0.4779` (near `full`'s `0.4808`) and `full_brier` to `0.1465` (near `full`'s `0.1459`), much stronger than unweighted `audit_10` (`0.4597` recall, `0.1512` Brier).
    - In RF, `ipw_10` stayed around `0.4874` recall and `0.1420` Brier (no clear gain over `selective_60`).

**Next:** Generate poster charts and build the QuantFusion-2027 poster once we have the format.
