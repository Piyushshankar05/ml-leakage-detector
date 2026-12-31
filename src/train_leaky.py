"""Step 4: INTENTIONAL data leakage demonstrations.

WARNING: Every pipeline in this file is DELIBERATELY WRONG for educational
purposes. Never use these patterns in real ML projects!
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED, TARGET_COL
from src.explore import load_data
from src.pipeline import (
    CATEGORICAL_FEATURES,
    CLEAN_FEATURES,
    NUMERIC_FEATURES,
    TEST_SIZE,
    build_preprocessor,
    get_cv,
    split_data,
)
from src.train_clean import SCORING, evaluate_metrics, get_models


def run_leaky_target_encoding(
    df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """INTENTIONAL MISTAKE #1: Target encoding BEFORE the train/test split.

    Computes mean `survived` per category using ALL rows (train + test)
    before calling train_test_split. Test labels leak into training features!
    """
    if df is None:
        df = load_data()

    # --- INTENTIONAL LEAKAGE START ---
    # We compute target means on the FULL dataset (including future test rows!).
    leaky_df = df[CLEAN_FEATURES + [TARGET_COL]].copy()
    for col in CATEGORICAL_FEATURES:
        filled = leaky_df[col].fillna("MISSING")
        target_means = leaky_df.groupby(filled)[TARGET_COL].mean()
        leaky_df[f"{col}_target_enc"] = filled.map(target_means)

    leaky_numeric = NUMERIC_FEATURES + [f"{c}_target_enc" for c in CATEGORICAL_FEATURES]
    X = leaky_df[leaky_numeric]
    y = leaky_df[TARGET_COL]

    # Split happens AFTER target encoding — too late, leakage already happened!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    # --- INTENTIONAL LEAKAGE END ---

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                leaky_numeric,
            )
        ]
    )

    cv = get_cv()
    cv_rows = []
    test_rows = []

    label = "Leaky #1: Target Enc Before Split (INTENTIONAL)"
    for name, model in get_models().items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        cv_rows.append(
            {
                "version": label,
                "model": name,
                "accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
                "precision": round(float(cv_scores["test_precision"].mean()), 4),
                "recall": round(float(cv_scores["test_recall"].mean()), 4),
                "f1": round(float(cv_scores["test_f1"].mean()), 4),
            }
        )

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_rows.append({"version": label, "model": name, **evaluate_metrics(y_test, y_pred)})

    return pd.DataFrame(cv_rows), pd.DataFrame(test_rows)


def run_leaky_target_column(
    df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """INTENTIONAL MISTAKE #2: Using a column (`alive`) that reveals the answer.

    The `alive` column is simply 'yes'/'no' text directly mirroring `survived`.
    Including it lets the model cheat instead of learning real patterns.
    """
    if df is None:
        df = load_data()

    # --- INTENTIONAL LEAKAGE START ---
    leaky_cat = CATEGORICAL_FEATURES + ["alive"]
    leaky_features = NUMERIC_FEATURES + leaky_cat
    # --- INTENTIONAL LEAKAGE END ---

    X_train, X_test, y_train, y_test = split_data(df, features=leaky_features)
    preprocessor = build_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=leaky_cat,
    )

    cv = get_cv()
    cv_rows = []
    test_rows = []

    label = "Leaky #2: 'alive' Column Included (INTENTIONAL)"
    for name, model in get_models().items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        cv_rows.append(
            {
                "version": label,
                "model": name,
                "accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
                "precision": round(float(cv_scores["test_precision"].mean()), 4),
                "recall": round(float(cv_scores["test_recall"].mean()), 4),
                "f1": round(float(cv_scores["test_f1"].mean()), 4),
            }
        )

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_rows.append({"version": label, "model": name, **evaluate_metrics(y_test, y_pred)})

    return pd.DataFrame(cv_rows), pd.DataFrame(test_rows)


def main() -> None:
    print("WARNING: Running INTENTIONAL data leakage demos for learning only!\n")

    cv1, test1 = run_leaky_target_encoding()
    print("=== [INTENTIONAL LEAKAGE #1] Target Encoding Before Split — CV ===")
    print(cv1.to_string(index=False))
    print("\n=== [INTENTIONAL LEAKAGE #1] Target Encoding Before Split — Test ===")
    print(test1.to_string(index=False))

    cv2, test2 = run_leaky_target_column()
    print("\n=== [INTENTIONAL LEAKAGE #2] 'alive' Column Included — CV ===")
    print(cv2.to_string(index=False))
    print("\n=== [INTENTIONAL LEAKAGE #2] 'alive' Column Included — Test ===")
    print(test2.to_string(index=False))


if __name__ == "__main__":
    main()
