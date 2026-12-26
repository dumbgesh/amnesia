# Dataset audit

**Status:** Done.

## Quick numbers

- **Rows:** 30,000
- **Features:** 23 (`X1`–`X23`, all `int64`)
- **Target:** `Y` (`0` = paid on time: 23,364; `1` = default: 6,636)
- **Missing values:** 0
- **Duplicate rows:** 35 (kept as-is for now)

## Weird / undocumented codes & what we did

- **`X3` (Education):** The official UCI list only mentions `1` (grad school), `2` (university), `3` (high school), and `4` (others). In the data we also saw `0` (14 rows), `5` (280 rows), and `6` (51 rows).
  - *What we decided:* Group `0, 5, 6` into `4` (others) during cleaning so we don't drop rows or end up with tiny noisy categories.
- **`X4` (Marriage):** Official codes are `1` (married), `2` (single), `3` (others). We also saw `0` (54 rows).
  - *What we decided:* Group `0` into `3` (others).
- **`X6`–`X11` (Past repayment status):** The original UCI table only lists `-1` (paid on time) and `1`–`9` (months late). Most rows actually have `-2` (~9%–16% per month) or `0` (~49%–56% per month). Follow-up notes explain `-2` as "no card use" and `0` as "revolving credit / minimum paid".
  - *What we decided:* Keep `-2` and `0` as valid values.

## Leakage & proxy check

- All 23 features (`X1`–`X23`) happen before the October 2005 default target (`Y`), so nothing leaks from the future.
- `X1` (credit limit) and `X6`–`X23` (6 months of bills and payments) come from existing credit-card accounts rather than fresh loan applications. We keep all 23 features and treat them as the applicant's credit snapshot when the decision is made.

## Note on the dataset

This dataset tracks existing credit-card clients in Taiwan, not real people rejected for a loan. We use it as a stand-in to test what happens when outcomes are only seen for approved applicants.
