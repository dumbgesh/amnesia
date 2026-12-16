from pathlib import Path

import pandas as pd


def main():
    raw_path = Path("data/raw/default_of_credit_card_clients.csv")
    df = pd.read_csv(raw_path)

    # Map undocumented Education (X3) and Marriage (X4) codes to "others"
    df["X3"] = df["X3"].replace({0: 4, 5: 4, 6: 4})
    df["X4"] = df["X4"].replace({0: 3})

    out_path = Path("data/processed/clean_credit_data.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    print("X3:", df["X3"].value_counts().sort_index().to_dict())
    print("X4:", df["X4"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
