from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42


def top_20_recall(y_true, y_prob):
    top_k = int(0.2 * len(y_true))
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    return float(np.asarray(y_true)[top_idx].sum() / np.sum(y_true))


def main():
    df = pd.read_csv(Path("data/processed/clean_credit_data.csv"))
    X = df.drop(columns=["Y"])
    y = df["Y"]

    # 20% fixed eval set, 40% initial train set, 40% reserved for 4 cohorts
    X_rest, X_eval, y_rest, y_eval = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    X_train, _, y_train, _ = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED
    )

    cat_cols = ["X2", "X3", "X4"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1
        ),
    }

    print(f"Train rows: {len(X_train)} | Eval rows: {len(X_eval)}")
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_eval)[:, 1]

        auc = roc_auc_score(y_eval, y_prob)
        brier = brier_score_loss(y_eval, y_prob)
        recall_20 = top_20_recall(y_eval, y_prob)

        print(
            f"{name:18s} | ROC-AUC: {auc:.4f} | Brier: {brier:.4f} | Top-20% Recall: {recall_20:.4f}"
        )


if __name__ == "__main__":
    main()

