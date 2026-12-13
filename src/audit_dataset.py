from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def main() -> None:
    """Download UCI dataset 350, save a local copy, and print a basic audit."""
    print("Fetching UCI Default of Credit Card Clients (dataset 350)...")
    dataset = fetch_ucirepo(id=350)

    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    if targets.shape[1] != 1:
        raise ValueError(
            f"Expected one target column, found {targets.shape[1]}: "
            f"{list(targets.columns)}"
        )

    target_name = str(targets.columns[0])
    full_data = pd.concat(
        [features.reset_index(drop=True), targets.reset_index(drop=True)],
        axis=1,
    )

    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "default_of_credit_card_clients.csv"
    full_data.to_csv(raw_path, index=False)

    missing_by_column = (
        full_data.isna().sum().astype(int).to_dict()
    )
    class_distribution = (
        targets[target_name]
        .value_counts(dropna=False)
        .sort_index()
        .astype(int)
        .to_dict()
    )

    summary = {
        "dataset_id": 350,
        "dataset_name": "Default of Credit Card Clients",
        "feature_rows": int(features.shape[0]),
        "feature_columns": int(features.shape[1]),
        "target_name": target_name,
        "target_rows": int(targets.shape[0]),
        "missing_values_total": int(full_data.isna().sum().sum()),
        "missing_values_by_column": missing_by_column,
        "duplicate_feature_rows": int(features.duplicated().sum()),
        "duplicate_full_rows": int(full_data.duplicated().sum()),
        "target_class_distribution": {
            str(key): value for key, value in class_distribution.items()
        },
        "columns": [str(column) for column in full_data.columns],
        "local_csv": str(raw_path),
    }

    audit_path = processed_dir / "dataset_audit.json"
    audit_path.write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    print("\nDATASET AUDIT")
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved raw data to: {raw_path}")
    print(f"Saved audit summary to: {audit_path}")
    print("\nNote: local data files are intentionally excluded from Git.")


if __name__ == "__main__":
    main()
