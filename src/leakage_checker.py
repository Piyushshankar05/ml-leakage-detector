"""Step 6: Simple heuristic checker to flag suspicious (potentially leaky) features."""

import pandas as pd

from src.config import TARGET_COL
from src.explore import load_data


def _categorical_target_purity(series: pd.Series, target: pd.Series) -> float:
    """Fraction of rows predicted correctly by mapping each category to its majority target."""
    valid = pd.DataFrame({"feature": series, "target": target}).dropna()
    if valid.empty:
        return 0.0
    correct = valid.groupby("feature")["target"].apply(
        lambda s: s.value_counts().iloc[0]
    ).sum()
    return float(correct / len(valid))


def find_suspicious_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    corr_threshold: float = 0.95,
    purity_threshold: float = 0.95,
    max_categories: int = 20,
) -> list[dict]:
    """Flag columns that look suspiciously close to the target.

    Checks two simple data-driven signals:
    1. Numeric/boolean absolute Pearson correlation >= ``corr_threshold``.
    2. Low-cardinality categorical majority-class purity >= ``purity_threshold``.

    Returns a list of dicts describing each flagged feature.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    target = df[target_col]
    findings: list[dict] = []

    for col in df.columns:
        if col == target_col:
            continue

        series = df[col]
        non_null = series.dropna()
        if non_null.empty or non_null.nunique() <= 1:
            continue

        # Check 1: Numeric / boolean correlation with target
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            numeric_target = pd.to_numeric(target, errors="coerce")
            numeric_feature = series.astype(float)
            corr = abs(numeric_feature.corr(numeric_target))
            if pd.notna(corr) and corr >= corr_threshold:
                findings.append(
                    {
                        "feature": col,
                        "check": "high_target_correlation",
                        "score": round(float(corr), 4),
                        "reason": (
                            f"Absolute correlation with '{target_col}' is "
                            f"{corr:.4f} (>= {corr_threshold:.2f})."
                        ),
                    }
                )
            continue

        # Check 2: Low-cardinality categorical mapping purity
        nunique = non_null.nunique()
        if nunique <= max_categories:
            purity = _categorical_target_purity(series, target)
            if purity >= purity_threshold:
                findings.append(
                    {
                        "feature": col,
                        "check": "near_perfect_category_mapping",
                        "score": round(float(purity), 4),
                        "reason": (
                            f"Single column predicts '{target_col}' with "
                            f"{purity:.4f} purity (>= {purity_threshold:.2f})."
                        ),
                    }
                )

    return findings


def main() -> None:
    df = load_data()
    findings = find_suspicious_features(df, target_col=TARGET_COL)

    print("=== Suspicious Feature Check (Titanic Dataset) ===")
    if not findings:
        print("No suspicious features found.")
    else:
        print(pd.DataFrame(findings).to_string(index=False))


if __name__ == "__main__":
    main()
