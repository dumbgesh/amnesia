# Dataset audit

**Status:** Pending local inspection.

Run:

```bash
python -m src.audit_dataset
```

Then record the following here using the actual output:

- Dataset row and feature counts.
- Target column name, coding and class distribution.
- Missing values and duplicate records.
- Column names and data types.
- Unusual or undocumented categorical codes.
- Potential target leakage or features that would not be available at the simulated decision point.
- Any cleaning decisions, with reasons.

## Important interpretation note

The UCI Default of Credit Card Clients data describes existing credit-card clients in Taiwan and their next-month default outcome. It does not identify actual loan applications that were rejected by a lender. The research uses it as a proxy to simulate selective outcome observation. Do not describe the dataset as a real rejected-applicant sample.
