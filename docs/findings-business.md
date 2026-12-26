# What We Found (Plain-Language Summary)

## The basic idea
When a bank uses AI to decide who gets a loan:
- If the bank says **yes**, it later finds out whether that person paid back or defaulted.
- If the bank says **no**, it **never finds out** what would have happened.

If the bank keeps updating its AI using **only the people it approved**, the AI slowly stops seeing the kinds of people it turned away. Over time, **blind spots** form—a bit like studying only the practice questions you already get right.

To test this safely, we ran a simulation using 30,000 credit-card records from Taiwan as a stand-in for loan applications.

---

## 5 simple takeaways

### 1. The bank's own dashboard can look fine while things get worse
- When the AI only checks the **approved** customers it can see, its scores actually look like they are improving (ranking score went up from `51.8%` to `55.6%`, with slightly lower error).
- Meanwhile, across **everyone** who applied, its ability to catch the riskiest 20% of defaulters quietly dropped (`47.4%` down to `44.9%`).
- **Why this matters:** A bank looking only at its approved-loan report sees a green light, even while hidden risk is building up outside its view.

### 2. Riskier customer groups slowly fade out of the AI's view
- Because people with **lower credit limits** looked riskier, the AI rejected more of them.
- Over just 4 update cycles (at a 60% approval rate), low-limit customers shrank from **~26% of the AI's training data down to ~20%–22%**, while high-limit customers grew from **~32% to ~35%–37%**.
- At the same time, the AI's risk estimates became less accurate.

### 3. Starting with less data makes the drop much clearer
- When we started the AI with a smaller base (3,000 records) and ran 7 update cycles, the simpler model (**Logistic Regression**) got worse **every single cycle**—dropping from **47.4% down to 44.9%** on catching high-risk defaulters (compared to **48.1%** when all outcomes were visible).
- A more complex model (**Random Forest**) held up better on ranking, but still trailed behind a model that saw all outcomes.

### 4. Checking a small sample of rejections—and weighting them—fixes most of the drop
- Instead of rejecting risky applicants blindly, we tried **randomly checking ("auditing") 10% of the rejected group** so the AI still sees some outcomes from that side.
- Just adding those checked cases equally brought back about **one-third** of the lost performance in the simpler model.
- When we **weighted** each checked case properly (counting each 1-in-10 check for the 10 similar people it represents), the simpler model recovered almost **90% of the lost performance** (`47.8%`, right next to the `48.1%` full-data benchmark).

### 5. A simple early-warning score catches the blind spot early
- Watching how much customer groups shrink plus how much risk scores drift gave an **early-warning score that jumped ~8–10× higher** under selective feedback, flagging the problem even when headline accuracy looked flat.

---

## Keep in mind
- This was a **simulation** using existing credit-card clients in Taiwan, not real rejected bank loans.
- It shows **how** approved-only retraining creates blind spots, not an exact forecast for a specific bank.
