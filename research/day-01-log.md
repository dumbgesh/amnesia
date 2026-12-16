### Day 1 – Dataset audit

**15 Dec 2026**

- Fetched the UCI credit card default dataset.
- Total 30,000 rows and 23 feature columns.
- No missing values found.
- Found 35 duplicate rows. Didn't remove them for now.
- Target column is `Y`.

Class distribution:
- 0 → 23,364 (77.88%)
- 1 → 6,636 (22.12%)

All columns are currently `int64`.

First look seems fine. Target is imbalanced, so accuracy alone probably won't be useful for evaluation.

**Next:** Understand what each feature means and check which columns are categorical/numerical before modelling.