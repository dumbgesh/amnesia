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

SEEDS = [42, 43, 44, 45, 46]
APPROVAL_RATE = 0.60


def top_20_recall(y_true, y_prob):
    top_k = int(0.2 * len(y_true))
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    return float(np.asarray(y_true)[top_idx].sum() / np.sum(y_true))


def make_pipeline(model_name, num_cols, cat_cols, seed):
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    if model_name == "LogisticRegression":
        clf = LogisticRegression(max_iter=1000, random_state=seed)
    else:
        clf = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1
        )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def run_seed(df, seed):
    X = df.drop(columns=["Y"])
    y = df["Y"]

    X_rest, X_eval, y_rest, y_eval = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_init, X_pool, y_init, y_pool = train_test_split(
        X_rest, y_rest, train_size=3000, stratify=y_rest, random_state=seed
    )

    skf = StratifiedKFold(n_splits=7, shuffle=True, random_state=seed)
    cohorts = [
        (X_pool.iloc[idx], y_pool.iloc[idx]) for _, idx in skf.split(X_pool, y_pool)
    ]

    cat_cols = ["X2", "X3", "X4"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    conditions = [
        ("full", 1.0, 0.0),
        ("selective_60", APPROVAL_RATE, 0.0),
        ("audit_5", APPROVAL_RATE, 0.05),
        ("audit_10", APPROVAL_RATE, 0.10),
    ]

    rng = np.random.default_rng(seed)
    rows = []

    for model_name in ["LogisticRegression", "RandomForest"]:
        for cond_name, app_rate, audit_rate in conditions:
            X_train = X_init.copy()
            y_train = y_init.copy()
            base_pipe = make_pipeline(model_name, num_cols, cat_cols, seed)

            pipe = clone(base_pipe)
            pipe.fit(X_train, y_train)
            y_prob = pipe.predict_proba(X_eval)[:, 1]
            rows.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "condition": cond_name,
                    "cycle": 0,
                    "roc_auc": roc_auc_score(y_eval, y_prob),
                    "brier": brier_score_loss(y_eval, y_prob),
                    "top20_recall": top_20_recall(y_eval, y_prob),
                }
            )

            for cycle, (X_coh, y_coh) in enumerate(cohorts, start=1):
                if cond_name == "full":
                    X_new, y_new = X_coh, y_coh
                else:
                    probs = pipe.predict_proba(X_coh)[:, 1]
                    order = np.argsort(probs)
                    n_app = int(app_rate * len(X_coh))
                    app_idx = order[:n_app]
                    rej_idx = order[n_app:]

                    if audit_rate > 0 and len(rej_idx) > 0:
                        n_audit = int(audit_rate * len(rej_idx))
                        audit_idx = rng.choice(rej_idx, size=n_audit, replace=False)
                        obs_idx = np.concatenate([app_idx, audit_idx])
                    else:
                        obs_idx = app_idx

                    X_new, y_new = X_coh.iloc[obs_idx], y_coh.iloc[obs_idx]

                X_train = pd.concat([X_train, X_new], ignore_index=True)
                y_train = pd.concat([y_train, y_new], ignore_index=True)

                pipe = clone(base_pipe)
                pipe.fit(X_train, y_train)
                y_prob = pipe.predict_proba(X_eval)[:, 1]
                rows.append(
                    {
                        "seed": seed,
                        "model": model_name,
                        "condition": cond_name,
                        "cycle": cycle,
                        "roc_auc": roc_auc_score(y_eval, y_prob),
                        "brier": brier_score_loss(y_eval, y_prob),
                        "top20_recall": top_20_recall(y_eval, y_prob),
                    }
                )
    return rows


def main():
    df = pd.read_csv(Path("data/processed/clean_credit_data.csv"))
    all_rows = []
    for seed in SEEDS:
        all_rows.extend(run_seed(df, seed))

    res = pd.DataFrame(all_rows)
    out_path = Path("data/processed/mitigation_audit_results.csv")
    res.to_csv(out_path, index=False)

    summary = (
        res[res["cycle"].isin([0, 7])]
        .groupby(["model", "condition", "cycle"])[["roc_auc", "brier", "top20_recall"]]
        .mean()
        .round(4)
    )
    print(f"Saved {len(res)} rows to {out_path}\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
