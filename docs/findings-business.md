# What We Found (Plain-Language Summary)

## The Big Idea
When a bank uses AI to decide who gets a loan:
- If the bank **approves** someone, it later finds out whether they paid the loan back or defaulted.
- If the bank **rejects** someone, it **never finds out** what would have happened.

If the bank keeps updating its AI model using **only the people it approved**, the AI slowly stops seeing the kinds of people it rejected. Over time, this can create **blind spots**—like studying only the practice questions you already know how to answer.

To test this safely, we ran a computer simulation using 30,000 real credit-card records from Taiwan as a stand-in for loan applications.

---

## 4 Key Findings

### 1. Overall scores can look "fine" even while blind spots are forming
- When the AI started with a large, balanced set of past data (12,000 records), its headline scorecard barely moved over 4 update cycles—even though it missed seeing ~1,800 defaults in the rejected group.
- **Why this matters for a business:** A bank checking only its top-line accuracy report might think nothing is wrong, while the model is quietly losing sight of certain customers.

### 2. Riskier customer groups slowly disappear from the AI's view
- Because people with **lower credit limits** looked riskier, the AI rejected more of them.
- Over just 4 cycles (at a 60% approval rate), low-limit customers shrank from **~26% of the AI's training data down to ~20%–22%**, while high-limit customers grew from **~32% to ~35%–37%**.
- At the same time, the AI's risk estimates became less accurate (worse calibration).

### 3. When the AI starts with less data, performance steadily drops
- When we started the AI with a smaller base (3,000 records) and ran 7 update cycles, the simpler model (**Logistic Regression**) got worse **every single cycle**:
  - Its ability to catch the riskiest 20% of defaulters dropped from **47.4% down to 44.9%** (compared to **48.1%** when all outcomes were visible).
  - Its risk-score accuracy also steadily worsened.
- A more complex model (**Random Forest**) held up better on ranking, but still lagged behind a model that saw all outcomes.

### 4. Auditing a small sample of rejected applicants helps
- Instead of rejecting 100% of risky applicants blindly, we tested **randomly checking ("auditing") 5% or 10% of the rejected group** so the AI still sees some outcomes from that side.
- Auditing **10%** of rejected applications recovered roughly **one-third of the lost performance** in the simpler model—and nudged risk-score accuracy in the right direction for both models.
- It did not fix the problem completely on its own, which suggests a bank may need either a slightly larger audit or smarter re-weighting of audited cases.

---

## Important Caveat
- This was a **controlled simulation** using existing credit-card clients in Taiwan, not real rejected bank loans.
- The results show **how** selective feedback can create blind spots, not an exact forecast for a specific bank.
