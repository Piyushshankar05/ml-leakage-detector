"""Step 5: Compare clean vs leaky pipelines side by side."""

import pandas as pd

from src.explore import load_data
from src.train_clean import train_and_evaluate_clean
from src.train_leaky import run_leaky_target_column, run_leaky_target_encoding


def _add_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Add accuracy and F1 difference vs the Clean Pipeline for each model."""
    clean_lookup = (
        df[df["version"] == "Clean Pipeline"]
        .set_index("model")[["accuracy", "f1"]]
        .to_dict("index")
    )
    out = df.copy()
    out["acc_diff"] = [
        round(row["accuracy"] - clean_lookup[row["model"]]["accuracy"], 4)
        for _, row in out.iterrows()
    ]
    out["f1_diff"] = [
        round(row["f1"] - clean_lookup[row["model"]]["f1"], 4)
        for _, row in out.iterrows()
    ]
    return out


def build_comparison_tables(
    df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cv_comparison_df, test_comparison_df) with deltas vs clean baseline."""
    if df is None:
        df = load_data()

    clean_cv, clean_test = train_and_evaluate_clean(df)
    leaky1_cv, leaky1_test = run_leaky_target_encoding(df)
    leaky2_cv, leaky2_test = run_leaky_target_column(df)

    cv_all = pd.concat([clean_cv, leaky1_cv, leaky2_cv], ignore_index=True)
    test_all = pd.concat([clean_test, leaky1_test, leaky2_test], ignore_index=True)

    return _add_deltas(cv_all), _add_deltas(test_all)


def main() -> None:
    cv_comp, test_comp = build_comparison_tables()

    print("=== 5-Fold Stratified CV Comparison (Clean vs Leaky) ===")
    print(cv_comp.to_string(index=False))

    print("\n=== Hold-out Test Set Comparison (Clean vs Leaky) ===")
    print(test_comp.to_string(index=False))


if __name__ == "__main__":
    main()
