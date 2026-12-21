# What We Found (Plain-Language Summary)

## The Big Idea
When a bank uses AI to decide who gets a loan:
- If the bank **approves** someone, it later finds out whether they paid the loan back or defaulted.
- If the bank **rejects** someone, it **never finds out** what would have happened.

If the bank keeps updating its AI model using **only the people it approved**, the AI slowly stops seeing the kinds of people it rejected. Over time, this can create **blind spots**—like studying only the practice questions you already know how to answer.

To test this safely, we ran a computer simulation using 30,000 real credit-card records from Taiwan as a stand-in for loan applications.

---

## 4 Key Findings

### 1. The bank's dashboard can look "better" even as blind spots grow
- When the AI only checks its own **approved** customers, its scores actually look like they are improving (rising from `51.8%` to `55.6%` ranking score, with lower error).
- Meanwhile, across **all** applicants, its ability to catch the riskiest 20% of defaulters is quietly dropping (`47.4%` down to `44.9%`).
- **Why this matters for a business:** A bank looking only at its approved-loan dashboard sees a green light, while hidden risk is building up outside its view.

### 2. Riskier customer groups slowly disappear from the AI's view
- Because people with **lower credit limits** looked riskier, the AI rejected more of them.
- Over just 4 cycles (at a 60% approval rate), low-limit customers shrank from **~26% of the AI's training data down to ~20%–22%**, while high-limit customers grew from **~32% to ~35%–37%**.
- At the same time, the AI's risk estimates became less accurate (worse calibration).

### 3. When the AI starts with less data, performance steadily drops
- When we started the AI with a smaller base (3,000 records) and ran 7 update cycles, the simpler model (**Logistic Regression**) got worse **every single cycle**:
  - Its ability to catch the riskiest 20% of defaulters dropped from **47.4% down to 44.9%** (compared to **48.1%** when all outcomes were visible).
  - Its risk-score accuracy also steadily worsened.
- A more complex model (**Random Forest**) held up better on ranking, but still lagged behind a model that saw all outcomes.

### 4. Auditing a small sample—and weighting it properly—fixes most of the drift
- Instead of rejecting 100% of risky applicants blindly, we tested **randomly checking ("auditing") 10% of the rejected group** so the AI still sees some outcomes from that side.
- Just adding those audited cases equally recovered about **one-third** of the lost performance in the simpler model.
- When we **weighted** each audited case properly (Inverse Probability Weighting, so each 1-in-10 audit counts for the 10 similar people it represents), the simpler model recovered almost **90% of the lost performance** (`47.8%` recall, nearly matching the `48.1%` full-data benchmark).

### 5. A simple early-warning alarm catches the blind spot early
- Tracking how much customer groups shrink plus how much risk scores drift gave an **early-warning score that jumped ~8–10× higher** under selective feedback, flagging the problem even when headline accuracy looked flat.

---

## Important Caveat
- This was a **controlled simulation** using existing credit-card clients in Taiwan, not real rejected bank loans.
- The results show **how** selective feedback can create blind spots, not an exact forecast for a specific bank.
