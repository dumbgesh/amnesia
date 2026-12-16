### Day 2 – Feature inspection & preprocessing

**16 Dec 2026**

- Inspected value counts for `X2` (gender), `X3` (education), `X4` (marriage), and `X6`–`X11` (repayment status).
- `X2` only has `1` and `2`.
- Found undocumented codes in `X3` (`0`: 14, `5`: 280, `6`: 51) and `X4` (`0`: 54). Decided to map them to `others` (`4` for `X3`, `3` for `X4`) so we keep all 30,000 rows without tiny noisy categories.
- In `X6`–`X11`, `-2` (no consumption) and `0` (revolving credit) aren't in the original UCI table, but secondary sources consistently explain them and they make up most of the data (`0` is ~49%–56% per month). Kept both as valid values.
- Checked all 23 features for leakage: everything is measured before the Oct 2005 target `Y`, though `X1` and `X6`–`X23` are existing-account history (proxy assumption noted in `docs/dataset-audit.md`).
- Added `src/preprocess.py` and generated `data/processed/clean_credit_data.csv` (30,000 rows).

**Next:** Train a simple baseline model on the clean data and set up the selective-feedback simulation split.
