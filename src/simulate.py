from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
APPROVAL_RATES = [0.60, 0.75, 0.90]


def top_20_recall(y_true, y_prob):
    top_k = int(0.2 * len(y_true))
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    return float(np.asarray(y_true)[top_idx].sum() / np.sum(y_true))


def make_pipeline(model_name, num_cols, cat_cols):
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    if model_name == "LogisticRegression":
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
    else:
        clf = RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1
        )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def evaluate(pipe, X_eval, y_eval):
    y_prob = pipe.predict_proba(X_eval)[:, 1]
    return {
        "roc_auc": round(roc_auc_score(y_eval, y_prob), 4),
        "brier": round(brier_score_loss(y_eval, y_prob), 4),
        "top20_recall": round(top_20_recall(y_eval, y_prob), 4),
    }


def run_condition(
    model_name,
    condition,
    approval_rate,
    X_init,
    y_init,
    cohorts,
    X_eval,
    y_eval,
    num_cols,
    cat_cols,
):
    rows = []
    X_train = X_init.copy()
    y_train = y_init.copy()

    base_pipe = make_pipeline(model_name, num_cols, cat_cols)
    pipe = clone(base_pipe)
    pipe.fit(X_train, y_train)

    metrics = evaluate(pipe, X_eval, y_eval)
    rows.append(
        {
            "model": model_name,
            "condition": condition,
            "approval_rate": approval_rate,
            "cycle": 0,
            "train_rows": len(X_train),
            "train_defaults": int(y_train.sum()),
            **metrics,
        }
    )

    for cycle, (X_coh, y_coh) in enumerate(cohorts, start=1):
        if condition == "selective":
            probs = pipe.predict_proba(X_coh)[:, 1]
            n_approve = int(approval_rate * len(X_coh))
            approved_idx = np.argsort(probs)[:n_approve]
            X_new = X_coh.iloc[approved_idx]
            y_new = y_coh.iloc[approved_idx]
        else:
            X_new = X_coh
            y_new = y_coh

        X_train = pd.concat([X_train, X_new], ignore_index=True)
        y_train = pd.concat([y_train, y_new], ignore_index=True)

        pipe = clone(base_pipe)
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_eval, y_eval)

        rows.append(
            {
                "model": model_name,
                "condition": condition,
                "approval_rate": approval_rate,
                "cycle": cycle,
                "train_rows": len(X_train),
                "train_defaults": int(y_train.sum()),
                **metrics,
            }
        )

    return rows


def main():
    df = pd.read_csv(Path("data/processed/clean_credit_data.csv"))
    X = df.drop(columns=["Y"])
    y = df["Y"]

    X_rest, X_eval, y_rest, y_eval = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    X_init, X_pool, y_init, y_pool = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED
    )

    # Split the 40% pool into 4 stratified cohorts (3,000 rows each)
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    cohorts = [
        (X_pool.iloc[idx], y_pool.iloc[idx]) for _, idx in skf.split(X_pool, y_pool)
    ]

    cat_cols = ["X2", "X3", "X4"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    all_rows = []
    for model_name in ["LogisticRegression", "RandomForest"]:
        all_rows.extend(
            run_condition(
                model_name, "full", 1.0,
                X_init, y_init, cohorts, X_eval, y_eval, num_cols, cat_cols,
            )
        )
        for rate in APPROVAL_RATES:
            all_rows.extend(
                run_condition(
                    model_name, "selective", rate,
                    X_init, y_init, cohorts, X_eval, y_eval, num_cols, cat_cols,
                )
            )

    results = pd.DataFrame(all_rows)
    out_path = Path("data/processed/simulation_results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)

    print(f"Saved {len(results)} rows to {out_path}\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
