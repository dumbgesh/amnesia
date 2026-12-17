from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42


def make_groups(df):
    limit_tier = pd.cut(
        df["X1"],
        bins=[-1, 50000, 200000, float("inf")],
        labels=["low_limit", "mid_limit", "high_limit"],
    )
    age_group = pd.cut(
        df["X5"],
        bins=[0, 29, 45, 150],
        labels=["age_<30", "age_30_45", "age_>45"],
    )
    return {"limit_tier": limit_tier, "age_group": age_group}


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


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


def collect_metrics(model_name, condition, cycle, X_train, X_eval, y_eval, y_prob):
    eval_groups = make_groups(X_eval)
    train_groups = make_groups(X_train)

    top_k = int(0.2 * len(y_eval))
    top_mask = np.zeros(len(y_eval), dtype=bool)
    top_mask[np.argsort(y_prob)[::-1][:top_k]] = True

    ece = expected_calibration_error(y_eval, y_prob)
    y_eval_arr = np.asarray(y_eval)

    rows = []
    for scheme, eval_series in eval_groups.items():
        train_series = train_groups[scheme]
        for group_name in eval_series.cat.categories:
            g_eval = (eval_series == group_name).to_numpy()
            g_defaults = y_eval_arr[g_eval].sum()
            g_recall = (
                float((y_eval_arr[g_eval & top_mask]).sum() / g_defaults)
                if g_defaults > 0
                else 0.0
            )
            cal_bias = float(y_prob[g_eval].mean() - y_eval_arr[g_eval].mean())
            train_share = float((train_series == group_name).mean())

            rows.append(
                {
                    "model": model_name,
                    "condition": condition,
                    "cycle": cycle,
                    "overall_ece": round(ece, 4),
                    "scheme": scheme,
                    "group": group_name,
                    "train_share": round(train_share, 4),
                    "group_top20_recall": round(g_recall, 4),
                    "group_cal_bias": round(cal_bias, 4),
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

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    cohorts = [
        (X_pool.iloc[idx], y_pool.iloc[idx]) for _, idx in skf.split(X_pool, y_pool)
    ]

    cat_cols = ["X2", "X3", "X4"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    all_rows = []
    for model_name in ["LogisticRegression", "RandomForest"]:
        for condition, rate in [("full", 1.0), ("selective_60", 0.60)]:
            X_train = X_init.copy()
            y_train = y_init.copy()
            base_pipe = make_pipeline(model_name, num_cols, cat_cols)

            pipe = clone(base_pipe)
            pipe.fit(X_train, y_train)
            y_prob = pipe.predict_proba(X_eval)[:, 1]
            all_rows.extend(
                collect_metrics(model_name, condition, 0, X_train, X_eval, y_eval, y_prob)
            )

            for cycle, (X_coh, y_coh) in enumerate(cohorts, start=1):
                if condition == "full":
                    X_new, y_new = X_coh, y_coh
                else:
                    probs = pipe.predict_proba(X_coh)[:, 1]
                    idx = np.argsort(probs)[: int(rate * len(X_coh))]
                    X_new, y_new = X_coh.iloc[idx], y_coh.iloc[idx]

                X_train = pd.concat([X_train, X_new], ignore_index=True)
                y_train = pd.concat([y_train, y_new], ignore_index=True)

                pipe = clone(base_pipe)
                pipe.fit(X_train, y_train)
                y_prob = pipe.predict_proba(X_eval)[:, 1]
                all_rows.extend(
                    collect_metrics(model_name, condition, cycle, X_train, X_eval, y_eval, y_prob)
                )

    res = pd.DataFrame(all_rows)
    out_path = Path("data/processed/subgroup_results.csv")
    res.to_csv(out_path, index=False)

    print(f"Saved {len(res)} rows to {out_path}\n")
    summary = res[res["cycle"].isin([0, 4])]
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
