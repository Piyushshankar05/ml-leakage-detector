"""Step 1: Load and explore the Titanic dataset."""

import pandas as pd

from src.config import DATA_PATH, TARGET_COL


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Load the Titanic CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def explore_data(df: pd.DataFrame, target_col: str = TARGET_COL) -> None:
    """Print a short summary: shape, preview, missing values, and class balance."""
    print("=== Dataset Shape ===")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\n=== Columns & Data Types ===")
    print(df.dtypes.to_string())

    print("\n=== First 5 Rows ===")
    print(df.head().to_string())

    print("\n=== Missing Values ===")
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    missing_summary = pd.DataFrame(
        {"missing_count": missing_count, "missing_pct": missing_pct}
    )
    missing_only = missing_summary[missing_summary["missing_count"] > 0]
    if missing_only.empty:
        print("No missing values found.")
    else:
        print(missing_only.sort_values("missing_count", ascending=False).to_string())

    print(f"\n=== Class Balance ({target_col}) ===")
    counts = df[target_col].value_counts().sort_index()
    pcts = (df[target_col].value_counts(normalize=True).sort_index() * 100).round(2)
    balance_summary = pd.DataFrame({"count": counts, "percent": pcts})
    print(balance_summary.to_string())


def main() -> None:
    df = load_data()
    explore_data(df)


if __name__ == "__main__":
    main()
