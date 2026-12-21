# Amnesia Learning Guide — From Zero to Selective Feedback

This is a step-by-step guide to **every idea, math formula, and programming concept** we are using in **Amnesia**, written as a simple course from the basics up.

---

## Module 1: The Big Picture (What Are We Studying?)

### 1.1 Credit Risk in Simple Words
When a bank gives someone a loan or credit card, there are two outcomes:
- **`Y = 0` (No Default):** The person pays back on time.
- **`Y = 1` (Default):** The person fails to pay back.

A **credit-risk model** looks at information about a person (age, credit limit, past bills, past payments) and predicts a **probability of default** (`p`) between `0` and `1` (for example, `0.15` means a 15% chance of defaulting).

### 1.2 What Is "Selective Feedback" & Emergence?
In real life:
- If the bank **approves** an applicant, the bank later sees whether they paid back (`Y = 0`) or defaulted (`Y = 1`).
- If the bank **rejects** an applicant, the bank **never finds out** what would have happened.

Now imagine retraining the AI model every few months using **only the people it approved**:
1. Cycle 1: The model rejects people who look risky, so it never sees their true outcomes.
2. Cycle 2: The model is retrained only on the "safe-looking" approved group.
3. Over several cycles, a **blind spot** can **emerge**—not because anyone programmed a bug, but because the *loop itself* (approve → observe → retrain) cuts off part of the picture. In science, **emergence** means a big system-wide behavior appearing from simple repeated rules.

### 1.3 Our Dataset (A Proxy, Not Real Rejections)
We use the **UCI Default of Credit Card Clients** dataset (`30,000` people, `23` features `X1`–`X23`, target `Y`).
- Important: These are all *existing* credit-card users in Taiwan, not real rejected loan applicants.
- We use it as a **proxy** (a stand-in) because we *know* the true `Y` for all 30,000 people—so in our simulation we can **hide** `Y` from the model for "rejected" people, while still using the hidden `Y` to grade the model fairly.

---

## Module 2: Understanding & Cleaning the Data (What We Did First)

### 2.1 Rows, Columns, and Class Imbalance
- `30,000` rows (people), `23` feature columns (`X1`–`X23`), `1` target column (`Y`).
- `Y = 0`: `23,364` people (`77.88%`)
- `Y = 1`: `6,636` people (`22.12%`)

Because `78%` of people do **not** default, the dataset is **imbalanced**.
- *Why this matters:* A dumb model that always guesses `0` ("nobody defaults") would be right `78%` of the time—yet it would catch **0** defaulters! That's why we never judge a credit model by plain accuracy alone.

### 2.2 Two Types of Features
1. **Numerical features** (numbers where order and size matter):
   - `X1`: Credit limit (`LIMIT_BAL`)
   - `X5`: Age
   - `X12`–`X17`: Bill amounts
   - `X18`–`X23`: Payment amounts
   - `X6`–`X11`: Past repayment status (`-2` = no consumption, `-1` = paid duly, `0` = revolving credit/minimum payment, `1`–`8` = months late)
2. **Categorical features** (numbers used as *labels*, not quantities):
   - `X2`: Gender (`1` = male, `2` = female)
   - `X3`: Education (`1` = grad school, `2` = university, `3` = high school, `4` = others)
   - `X4`: Marriage (`1` = married, `2` = single, `3` = others)

### 2.3 Cleaning Undocumented Codes (`src/preprocess.py`)
When we inspected the data, we found a few codes not listed in the original UCI table:
- `X3` had `0`, `5`, `6` (345 rows total). We mapped them to `4` ("others").
- `X4` had `0` (54 rows). We mapped it to `3` ("others").
- `X6`–`X11` had `-2` and `0`, which are very common (~60–70% of rows) and mean "no consumption" and "revolving credit", so we kept them as-is.

### 2.4 Data Leakage
**Data leakage** means accidentally giving the model information during training that it wouldn't have in real life (for example, peeking at the test set's average or using future outcomes).
- All `X1`–`X23` happen *before* `Y`, so there is no future-target leakage.
- To prevent test-set leakage, we lock away our evaluation set *before* doing any scaling or training.

---

## Module 3: Preparing Data for the Model (Programming + Math)

### 3.1 Splitting the Data (`seed = 42`)
In `src/baseline.py`, we split the `30,000` rows into three parts:
1. **Evaluation Set (`20%` = `6,000` rows):** Locked away. We *never* train on it. Every model is graded on these exact same 6,000 people.
2. **Initial Training Set (`40%` = `12,000` rows):** Used to train our starting (**Cycle 0**) model.
3. **Simulation Pool (`40%` = `12,000` rows):** Saved for the 4 future retraining cycles (`3,000` people per cycle).

Two key terms:
- **Stratified split:** Keeps the same `~22.1%` default rate inside every piece.
- **`random_state=42` (seed):** Computers use pseudo-random numbers. Setting a fixed seed ensures that every time we run the code, we get the exact same split.

### 3.2 One-Hot Encoding (For Categories `X2, X3, X4`)
If `Education` is `1, 2, 3, 4`, a math equation might mistakenly think `4` is "four times bigger" than `1`.
**One-Hot Encoding** fixes this by turning one column into separate `0/1` switches:
- `Education = 2` becomes `[0, 1, 0, 0]` (not `1`, yes `2`, not `3`, not `4`).

### 3.3 Standardization / Z-Score Scaling (For Numbers)
`LIMIT_BAL` can be `500,000`, while `AGE` is `25` and `X6` is `2`. Without scaling, huge numbers dominate linear equations.

**Formula:**

$$
z = \frac{x - \mu}{\sigma}
$$

- `x`: the original value
- `μ` (mu): the average (mean) of that column **in the training set**
- `σ` (sigma): the standard deviation (spread) of that column **in the training set**

After scaling, every numeric column has mean `0` and standard deviation `1`.

### 3.4 `ColumnTransformer` and `Pipeline` (Programming Concept)
In Python's `scikit-learn`:
- **`ColumnTransformer`** applies `StandardScaler` to numeric columns and `OneHotEncoder` to categorical columns in one clean step.
- **`Pipeline`** chains `[preprocessor -> model]` together. When we call `pipe.fit(X_train, y_train)`, it computes `μ` and `σ` **only from `X_train`**, and when we call `pipe.predict_proba(X_eval)`, it automatically reuses those same `μ` and `σ` values on `X_eval`.

---

## Module 4: Our Two Models (How They Predict Default)

### 4.1 Logistic Regression (Linear + Sigmoid)
1. First, it computes a weighted sum (like a score):

$$
s = w_1 x_1 + w_2 x_2 + \dots + w_k x_k + b
$$

Each `wᵢ` is a weight the model learns (positive weight = pushes risk up; negative weight = pushes risk down).

2. Next, it squashes `s` (which could be `-100` or `+100`) into a probability between `0` and `1` using the **Sigmoid function**:

$$
p = \frac{1}{1 + e^{-s}}
$$

- If `s = 0`, `p = 0.5`.
- If `s` is very positive, `p → 1`.
- If `s` is very negative, `p → 0`.

### 4.2 Random Forest (Many Decision Trees Voting)
- A **Decision Tree** asks a sequence of yes/no questions (like *"Is `X6 >= 2`? If yes, is `LIMIT_BAL < 50,000`?"*) until it reaches a prediction.
- One tree alone can overfit (memorize noise).
- A **Random Forest** builds `200` slightly different trees (each seeing a random sample of rows and features) and **averages their probabilities**. Averaging many trees makes predictions much steadier.

---

## Module 5: How We Grade the Models (Metrics & Cycle 0 Results)

### 5.1 ROC-AUC (Ranking Ability)
- Imagine picking **1 random defaulter** and **1 random non-defaulter**.
- **ROC-AUC** is the probability that the model gave the defaulter a higher risk score `p` than the non-defaulter.
- `0.50` = random guessing (coin flip). `1.00` = perfect ranking.

### 5.2 Brier Score (Probability Accuracy)
**Formula:**

$$
\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2
$$

- `pᵢ` is the predicted probability (e.g., `0.8`), `yᵢ` is the true outcome (`1` or `0`).
- It measures the average squared error of the probabilities. **Lower is better** (`0.00` is perfect).

### 5.3 Top-20% Risk Recall (Catching High-Risk Borrowers)
Since `~22%` of the dataset defaults, we sort all `6,000` evaluation people from highest predicted risk `p` to lowest, and take the **top 20%** (`1,200` people).

**Formula:**

$$
\text{Top-20 Recall} = \frac{\text{actual defaulters inside the top 20 percent}}{\text{all actual defaulters in the evaluation set}}
$$

### 5.4 Our Actual Cycle 0 Baseline Results (`src/baseline.py`)
| Model | ROC-AUC | Brier Score | Top-20% Recall |
|---|---:|---:|---:|
| Logistic Regression | `0.7104` | `0.1463` | `0.4793` (~47.9%) |
| Random Forest | `0.7579` | `0.1392` | `0.5011` (~50.1%) |

---

## Module 6: What We Will Do Next (The Simulation Loop)

In the next step (`src/simulate.py`), we take the remaining `12,000` rows (split into **4 cohorts** of `3,000` rows each) and run a loop for **Cycles 1 to 4**:

```
For each Cohort (1 to 4):
  1. Current model predicts default probability p for all 3,000 people.
  2. Sort by p (lowest risk first) and approve the safest X% (e.g. 60%, 75%, or 90%).
  3. Two parallel worlds:
     - Selective Feedback: reveal Y ONLY for approved people -> add to training set.
     - Full Outcome:       reveal Y for ALL 3,000 people      -> add to training set.
  4. Retrain both models on their updated training sets.
  5. Grade both models on the EXACT SAME locked 6,000-row Evaluation Set.
```

By comparing **Selective Feedback** vs **Full Outcome** at each cycle, we can see directly if hiding rejected outcomes causes ROC-AUC, Brier score, or Top-20% recall to drift or degrade.

---

## Module 7: Inside `src/simulate.py` (What We Just Built & Observed)

### 7.1 New Programming Concepts Used
1. **`StratifiedKFold(n_splits=4, shuffle=True, random_state=42)`**
   - Splits the `12,000`-row simulation pool into `4` equal cohorts of `3,000` rows each, keeping the same `~22.1%` default rate in every cohort.
2. **`clone(base_pipe)`**
   - Creates a fresh, untrained copy of the `Pipeline` before each cycle so Cycle 2 doesn't accidentally reuse old weights or old scaling numbers from Cycle 1—it learns cleanly from the updated `X_train, y_train`.
3. **`np.argsort(probs)[:n_approve]`**
   - `np.argsort(probs)` returns the row positions sorted from **lowest** predicted default risk to **highest**.
   - Taking `[:n_approve]` selects the safest `60%` (`1,800`), `75%` (`2,250`), or `90%` (`2,700`) of applicants in that cohort.

### 7.2 What Actually Happened in Our First Run (`seed = 42`)
- **Defaults observed in training (`train_defaults`):**
  - In `full` mode, by Cycle 4 the model has seen `5,309` defaults out of `24,000` rows (`22.1%`).
  - In `selective` (`60%`), by Cycle 4 it has only seen `3,547` defaults (`LogisticRegression`) or `3,443` defaults (`RandomForest`) out of `19,200` rows (`~18%`)—the other `~1,800` defaults were in the rejected group and stayed hidden.
- **Metrics on the locked `6,000`-row Evaluation Set:**
  - `LogisticRegression` saw a small drop in Top-20% recall (`0.4793` → `0.4680` at `60%`, `0.4657` at `75%`) and slightly worse Brier score (`0.1463` → `0.1479`).
  - `RandomForest` barely changed (`0.5011` → `0.5072` at `60%`/`75%`, `0.5004` in `full`).
- **Why?** Because our initial unbiased training set (`12,000` rows) is already half of all training data, so 4 cycles of selective data only dilute it slowly. Next, we'll check **group-level blind spots** and **calibration error** to see if specific borrower groups are affected even when overall ROC-AUC looks flat!

---

## Module 8: Subgroup Blind Spots, Calibration Error, & Multi-Seed Runs

### 8.1 Expected Calibration Error (ECE)
A model is **well-calibrated** if, among people it gives a `30%` default probability to, about `30%` actually default.
To measure **ECE** (`src/subgroup_analysis.py`):
1. Split predictions into `10` probability buckets (`0.0–0.1`, `0.1–0.2`, ..., `0.9–1.0`).
2. In each bucket `b`, compare the average predicted probability `p̄_b` with the actual default rate `ȳ_b`:

$$
\text{ECE} = \sum_{b=1}^{10} \frac{n_b}{N} |\bar{p}_b - \bar{y}_b|
$$

- `n_b` is how many people fell in bucket `b`, `N` is total people (`6,000`). **Lower ECE = better probability calibration.**

### 8.2 What Subgroup Analysis Showed (`src/subgroup_analysis.py`)
We grouped borrowers by **credit limit (`X1`)** (`low_limit <= 50k`, `mid_limit`, `high_limit > 200k`) and **age (`X5`)**:
- **Representation shift:** Because `low_limit` borrowers looked riskier, `selective_60` approved fewer of them—so their share in the training set shrank from `25.8%` down to `20.4%` (Logistic Regression) and `22.3%` (Random Forest).
- **Calibration drift:** Under `full`, Random Forest's ECE improved (`0.0281` → `0.0246`), whereas under `selective_60` it worsened (`0.0281` → `0.0317`).

### 8.3 Why We Run Multiple Seeds (`src/small_init_experiment.py`)
One random split (`seed = 42`) could be lucky or unlucky. Running **5 different seeds (`42`–`46`)** and averaging the results tells us if a pattern is real.

When we started with a smaller unbiased base (`10%` = `3,000` rows) and ran `7` selective cycles (`60%` approval):
- **Logistic Regression** showed a clear, steady divergence:
  - `full`: Top-20% recall **rose** (`47.4%` → `48.1%`), Brier error **fell** (`0.1471` → `0.1459`).
  - `selective_60`: Top-20% recall **dropped every cycle** (`47.4%` → `44.9%`), Brier error **climbed every cycle** (`0.1471` → `0.1543`).
- **Random Forest** kept similar ranking (`ROC-AUC ~0.761`), but still lagged behind `full` on Brier (`0.1420` vs `0.1390`) and Top-20% recall (`49.2%` vs `50.0%`).

---

## Module 9: Mitigation — Controlled Outcome Audit (`src/mitigation_audit.py`)

### 9.1 The Idea
If the model goes blind because it *never* sees outcomes from rejected applicants, what happens if we randomly "audit" (reveal outcomes for) a small fraction—`5%` (`60` people) or `10%` (`120` people)—of the rejected group each cycle?

### 9.2 Programming Concept: `np.random.default_rng(seed)`
- `rng.choice(rej_idx, size=n_audit, replace=False)` picks `n_audit` unique rows at random from the rejected indices `rej_idx` without picking the same person twice (`replace=False`).
- Then `np.concatenate([app_idx, audit_idx])` combines the approved rows and the audited rejected rows into the training update for that cycle.

### 9.3 What Happened (5-Seed Average at Cycle 7)
- In **Logistic Regression**, auditing `5%` and `10%` of rejected rows **partially stopped the drift**:
  - Top-20% recall improved from `0.4493` (`selective_60`) → `0.4571` (`audit_5`) → `0.4597` (`audit_10`), recovering about one-third of the gap toward `full` (`0.4808`).
  - Brier error also improved steadily (`0.1543` → `0.1524` → `0.1512`).
- In **Random Forest**, Brier error improved slightly (`0.1420` → `0.1414`), while recall stayed near `~0.490–0.494`.
- **Takeaway:** Even a small random audit helps, because it keeps the model from completely losing sight of the rejected region—though unweighted small audits only *reduce* the gap rather than closing it completely.

---

## Module 10: The Observed-Only Illusion, Early Warning, & IPW (`src/paper_experiments.py`)

### 10.1 Why the Bank's Dashboard Can Lie (Observed vs. Full Population)
In real life, a bank can only grade its model on **approved** customers (`obs_auc`, `obs_brier`).
In our 5-seed run for Logistic Regression under `selective_60`:
- On the **observed 60%**, `obs_auc` *rose* (`0.5180` → `0.5559`) and `obs_brier` *improved* (`0.1157` → `0.1135`).
- On the **full 100% population**, `full_brier` *worsened* (`0.1471` → `0.1543`) and `full_recall20` *dropped* (`0.4740` → `0.4493`).
That gap is the core "algorithmic blinding" effect: the model looks fine on what it can see while losing sight of the wider population.

### 10.2 Early-Warning Score (`warning_score`)
We combined two simple signals into one warning index:

$$
\text{warning\_score} = \text{rep\_shift} + \max(0,\; \text{ECE}_t - \text{ECE}_0)
$$

- `rep_shift` is the largest change in credit-limit group share (`low_limit`, `mid_limit`, `high_limit`) in the training pool compared to Cycle 0.
- Under `full`, `warning_score` stayed near `0.01`. Under `selective_60`, it jumped to `0.1082` (LR) and `0.0831` (RF).

### 10.3 Inverse Probability Weighting (IPW)
When we audit `10%` (`p = 0.10`) of rejected applicants, each audited person represents `1 / 0.10 = 10` similar rejected people.
- **Weight formula:** `w = 1 / p_obs` (so approved people get weight `1`, audited rejected people get weight `10`).
- Passing `clf__sample_weight` to Logistic Regression recovered `full_recall20` all the way to `0.4779` (near `full`'s `0.4808`) and `full_brier` to `0.1465`—far better than unweighted `audit_10` (`0.4597`).




