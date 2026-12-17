### Day 3 – Baseline model & first selective-feedback simulation

**17 Dec 2026**

- Built and ran `src/baseline.py` (`seed = 42`):
  - Stratified split: `20%` eval (`6,000`), `40%` initial train (`12,000`), `40%` simulation pool (`12,000`).
  - Cycle 0 on eval set:
    - `LogisticRegression`: ROC-AUC `0.7104`, Brier `0.1463`, Top-20% recall `0.4793`
    - `RandomForest`: ROC-AUC `0.7579`, Brier `0.1392`, Top-20% recall `0.5011`
- Built and ran `src/simulate.py`:
  - Split the 40% pool into 4 stratified cohorts (`3,000` rows each).
  - Compared `full` (100% revealed) vs `selective` (`60%`, `75%`, `90%` lowest-risk approved) over 4 cycles.
  - Saved 40 rows of metrics to `data/processed/simulation_results.csv`.

**Initial observations (single seed = 42):**
- `LogisticRegression` showed a small drop in Top-20% recall under selective feedback (`0.4793` → `0.4680` at 60%, `0.4657` at 75%) and slightly worse Brier score (`0.1463` → `0.1477`/`0.1479`), while `full` stayed around `0.4763` and `0.1466`.
- `RandomForest` stayed mostly flat across all conditions (ROC-AUC ~`0.756`–`0.759`, Top-20% recall ~`0.500`–`0.507`).
- Possible reason why the effect is small so far: the Cycle 0 initial training set is already large (`12,000` unbiased rows), so 4 cohorts of `1,800`–`2,700` selective rows only shift the overall training mix slowly. Also we haven't checked subgroup representation or calibration error yet.

### Follow-up experiments (same day)

1. **Subgroup & calibration check (`src/subgroup_analysis.py`, `seed = 42`):**
   - Tracked `overall_ece` (10 bins) and subgroup `train_share`, `group_top20_recall`, and `group_cal_bias` across `limit_tier` (`X1`) and `age_group` (`X5`).
   - `low_limit` (`<= 50k`) share in training dropped under `selective_60` from `25.77%` to `20.37%` (LR) and `22.33%` (RF), while `high_limit` (`> 200k`) grew from `31.84%` to `36.96%` (LR) and `35.06%` (RF).
   - `overall_ece` worsened under `selective_60` for RF (`0.0281` → `0.0317`, vs `0.0246` in `full`) and LR (`0.0493` → `0.0507`, vs `0.0490` in `full`).
   - In LR, `high_limit` Top-20% recall dropped (`0.2693` → `0.2322` vs `0.2632` in `full`).

2. **Smaller initial training set + 5 seeds (`src/small_init_experiment.py`, seeds `42`–`46`, `n_estimators=100` for RF):**
   - `10%` initial train (`3,000` rows) + `7` cohorts (`3,000` rows each) at `60%` approval vs `full`.
   - Averaged across 5 seeds by Cycle 7:
     - `LogisticRegression`: `full` improved (`roc_auc` `0.7147` → `0.7192`, `brier` `0.1471` → `0.1459`, `top20_recall` `0.4740` → `0.4808`), whereas `selective_60` **degraded steadily every cycle** (`brier` `0.1471` → `0.1543`, `top20_recall` `0.4740` → `0.4493`, `3.15` points behind `full`).
     - `RandomForest`: `roc_auc` improved similarly in both (`0.7504` → `0.7603` `full` vs `0.7609` `selective_60`), but `selective_60` stalled on `brier` (`0.1420` vs `0.1390` `full`) and `top20_recall` (`0.4924` vs `0.4999` `full`).

3. **Controlled outcome audit mitigation (`src/mitigation_audit.py`, seeds `42`–`46`, `10%` initial train, 7 cycles):**
   - Tested revealing `5%` (`audit_5`, 60 rejected rows/cycle) and `10%` (`audit_10`, 120 rejected rows/cycle) of rejected outcomes alongside the `60%` approved rows.
   - Averaged across 5 seeds at Cycle 7:
     - `LogisticRegression`: `selective_60` (`0.4493` recall, `0.1543` Brier) → `audit_5` (`0.4571` recall, `0.1524` Brier) → `audit_10` (`0.4597` recall, `0.1512` Brier) vs `full` (`0.4808` recall, `0.1459` Brier). Auditing 10% of rejected rows recovered roughly a third of the recall and Brier gap.
     - `RandomForest`: Brier improved slightly (`0.1420` → `0.1414` at `audit_10`, vs `0.1390` `full`), while Top-20% recall stayed around `0.490–0.494` (vs `0.4999` `full`).

**Next:** Write up the full findings/limitations summary in `docs/` and `research/`, and wrap up the project.
