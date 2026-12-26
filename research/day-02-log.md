### Day 2 – Checking features & cleaning

**16 Dec 2026**

- Checked the actual values in `X2` (gender), `X3` (education), `X4` (marriage), and `X6`–`X11` (past repayment status).
- `X2` only has `1` and `2` — nothing weird there.
- `X3` had `0` (14), `5` (280), and `6` (51), and `X4` had `0` (54) that aren't in the official UCI list. Grouped them into `others` (`4` for `X3`, `3` for `X4`) so we keep all 30,000 rows without tiny noisy groups.
- In `X6`–`X11`, `-2` (no card use) and `0` (revolving credit) aren't in the original UCI table either, but follow-up notes explain both clearly and they make up most of the data (`0` is ~49%–56% each month). Kept both as-is.
- Checked all 23 features for leakage: everything is recorded before the Oct 2005 target `Y`, though `X1` and `X6`–`X23` are existing-account history (noted in `docs/dataset-audit.md`).
- Wrote `src/preprocess.py` and saved `data/processed/clean_credit_data.csv` (30,000 rows).

**Next:** Train a baseline model on the clean data and set up the simulation split.
