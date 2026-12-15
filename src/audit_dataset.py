import json
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def main():
    dataset = fetch_ucirepo(id=350)
    features = dataset.data.features
    targets = dataset.data.targets
    target_name = targets.columns[0]

    df = pd.concat([features, targets], axis=1)

    raw_path = Path("data/raw/default_of_credit_card_clients.csv")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    summary = {
        "rows": len(df),
        "feature_columns": features.shape[1],
        "target": target_name,
        "class_distribution": {
            str(k): int(v)
            for k, v in targets[target_name].value_counts(dropna=False).sort_index().items()
        },
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    audit_path = Path("data/processed/dataset_audit.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
