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
AUDIT_PROB = 0.10


def top_20_recall(y_true, y_prob):
    top_k = int(0.2 * len(y_true))
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    return float(np.asarray(y_true)[top_idx].sum() / np.sum(y_true))


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (
            (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
            if i == n_bins - 1
            else (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        )
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def limit_shares(df):
    tiers = pd.cut(
        df["X1"],
        bins=[-1, 50000, 200000, float("inf")],
        labels=["low_limit", "mid_limit", "high_limit"],
    )
    return tiers.value_counts(normalize=True).reindex(
        ["low_limit", "mid_limit", "high_limit"], fill_value=0.0
    ).to_numpy()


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


def eval_metrics(pipe, X_eval, y_eval, X_train, base_shares, base_ece):
    y_prob = pipe.predict_proba(X_eval)[:, 1]

    # Observed-only slice of eval (lowest-risk 60% that the model would approve)
    obs_k = int(APPROVAL_RATE * len(X_eval))
    obs_idx = np.argsort(y_prob)[:obs_k]
    y_eval_arr = np.asarray(y_eval)

    ece = expected_calibration_error(y_eval, y_prob)
    rep_shift = float(np.max(np.abs(limit_shares(X_train) - base_shares)))
    ece_shift = max(0.0, ece - base_ece)

    return {
        "full_auc": roc_auc_score(y_eval, y_prob),
        "obs_auc": roc_auc_score(y_eval_arr[obs_idx], y_prob[obs_idx]),
        "full_brier": brier_score_loss(y_eval, y_prob),
        "obs_brier": brier_score_loss(y_eval_arr[obs_idx], y_prob[obs_idx]),
        "full_recall20": top_20_recall(y_eval, y_prob),
        "ece": ece,
        "rep_shift": rep_shift,
        "warning_score": rep_shift + ece_shift,
    }, ece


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
    base_shares = limit_shares(X_init)
    rng = np.random.default_rng(seed)
    rows = []

    for model_name in ["LogisticRegression", "RandomForest"]:
        for condition in ["full", "selective_60", "ipw_10"]:
            X_train = X_init.copy()
            y_train = y_init.copy()
            weights = np.ones(len(X_train))
            base_pipe = make_pipeline(model_name, num_cols, cat_cols, seed)

            pipe = clone(base_pipe)
            pipe.fit(X_train, y_train, clf__sample_weight=weights)
            m0, base_ece = eval_metrics(
                pipe, X_eval, y_eval, X_train, base_shares, 0.0
            )
            m0["warning_score"] = 0.0
            rows.append({"seed": seed, "model": model_name, "condition": condition, "cycle": 0, **m0})

            for cycle, (X_coh, y_coh) in enumerate(cohorts, start=1):
                if condition == "full":
                    X_new, y_new = X_coh, y_coh
                    w_new = np.ones(len(X_coh))
                else:
                    probs = pipe.predict_proba(X_coh)[:, 1]
                    order = np.argsort(probs)
                    n_app = int(APPROVAL_RATE * len(X_coh))
                    app_idx = order[:n_app]
                    rej_idx = order[n_app:]

                    if condition == "ipw_10":
                        n_audit = int(AUDIT_PROB * len(rej_idx))
                        audit_idx = rng.choice(rej_idx, size=n_audit, replace=False)
                        obs_idx = np.concatenate([app_idx, audit_idx])
                        w_new = np.concatenate(
                            [np.ones(len(app_idx)), np.full(len(audit_idx), 1.0 / AUDIT_PROB)]
                        )
                    else:
                        obs_idx = app_idx
                        w_new = np.ones(len(app_idx))

                    X_new, y_new = X_coh.iloc[obs_idx], y_coh.iloc[obs_idx]

                X_train = pd.concat([X_train, X_new], ignore_index=True)
                y_train = pd.concat([y_train, y_new], ignore_index=True)
                weights = np.concatenate([weights, w_new])

                pipe = clone(base_pipe)
                pipe.fit(X_train, y_train, clf__sample_weight=weights)
                m, _ = eval_metrics(
                    pipe, X_eval, y_eval, X_train, base_shares, base_ece
                )
                rows.append({"seed": seed, "model": model_name, "condition": condition, "cycle": cycle, **m})

    return rows


def main():
    df = pd.read_csv(Path("data/processed/clean_credit_data.csv"))
    all_rows = []
    for seed in SEEDS:
        all_rows.extend(run_seed(df, seed))

    res = pd.DataFrame(all_rows)
    out_path = Path("data/processed/paper_experiments.csv")
    res.to_csv(out_path, index=False)

    summary = (
        res[res["cycle"].isin([0, 7])]
        .groupby(["model", "condition", "cycle"])[
            ["full_auc", "obs_auc", "full_brier", "obs_brier", "full_recall20", "warning_score"]
        ]
        .mean()
        .round(4)
    )
    print(f"Saved {len(res)} rows to {out_path}\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
