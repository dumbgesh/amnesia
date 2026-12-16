# Dataset audit

**Status:** Initial audit complete.

## Summary

- **Rows:** 30,000
- **Features:** 23 (`X1`–`X23`, all `int64`)
- **Target:** `Y` (`0` = no default: 23,364; `1` = default: 6,636)
- **Missing values:** 0
- **Duplicate rows:** 35 (currently retained)

## Undocumented codes & handling decisions

- **`X3` (Education):** Documented codes are `1` (graduate school), `2` (university), `3` (high school), `4` (others). Also found `0` (14), `5` (280), `6` (51).
  - *Decision:* Map `0, 5, 6` into `4` (others) during preprocessing so we keep all rows and avoid tiny noisy categories.
- **`X4` (Marriage):** Documented codes are `1` (married), `2` (single), `3` (others). Also found `0` (54).
  - *Decision:* Map `0` into `3` (others) during preprocessing.
- **`X6`–`X11` (Repayment status):** Documented codes are `-1` (pay duly) and `1`–`9` (months of delay). Also found `-2` (no consumption, ~9%–16% per month) and `0` (revolving credit, ~49%–56% per month).
  - *Decision:* Keep `-2` and `0` as valid status values.

## Leakage & decision-point check

- All 23 features (`X1`–`X23`) are recorded before the October 2005 default target (`Y`), so there is no direct target leakage.
- `X1` (`LIMIT_BAL`) and `X6`–`X23` (6 months of billing/payment history) come from existing credit-card accounts rather than fresh loan applications. We keep all 23 features and treat them as the applicant's available credit-history snapshot at the simulated decision point.

## Important interpretation note

The UCI Default of Credit Card Clients data describes existing credit-card clients in Taiwan and their next-month default outcome. It does not identify actual loan applications that were rejected by a lender. The research uses it as a proxy to simulate selective outcome observation. Do not describe the dataset as a real rejected-applicant sample.
