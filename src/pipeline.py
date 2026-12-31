"""Step 2: Leak-free train/test split, preprocessing Pipeline, and Stratified CV."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED, TARGET_COL
from src.explore import load_data

# Core clean features (no leakage, no duplicates, no 77%-missing deck column)
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
CLEAN_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Why other columns are excluded from the clean pipeline
EXCLUDED_COLUMNS = {
    "survived": "Target column (what we want to predict)",
    "alive": "DATA LEAKAGE — exact text copy of survived",
    "deck": "77.22% missing values",
    "class": "Duplicate of pclass",
    "embark_town": "Duplicate of embarked",
    "who": "Derived from sex and age (redundant)",
    "adult_male": "Derived from sex and age (redundant)",
    "alone": "Derived from sibsp and parch (redundant)",
}

TEST_SIZE = 0.2
N_SPLITS = 5


def split_data(
    df: pd.DataFrame,
    features: list[str] = CLEAN_FEATURES,
    target_col: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
):
    """Split raw data into train and test sets FIRST (stratified by target)."""
    X = df[features].copy()
    y = df[target_col].copy()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(
    numeric_features: list[str] = NUMERIC_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical preprocessing."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def build_pipeline(model) -> Pipeline:
    """Wrap preprocessing and a model inside one leak-free sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def get_cv(n_splits: int = N_SPLITS, random_state: int = RANDOM_SEED) -> StratifiedKFold:
    """Return a StratifiedKFold splitter with a fixed random seed."""
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def main() -> None:
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("=== Train / Test Split (Split FIRST!) ===")
    print(f"X_train: {X_train.shape}, y_train survival rate: {y_train.mean():.4f}")
    print(f"X_test:  {X_test.shape}, y_test survival rate:  {y_test.mean():.4f}")

    # Fit preprocessor ONLY on training data to verify there is no leakage
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    print("\n=== Preprocessor Output (fitted on X_train ONLY) ===")
    print(f"Transformed X_train shape: {X_train_processed.shape}")
    print(f"Transformed X_test shape:  {X_test_processed.shape}")
    print(f"Output features ({len(feature_names)}): {list(feature_names)}")

    print(f"\n=== Stratified {N_SPLITS}-Fold CV on X_train ===")
    cv = get_cv()
    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        val_rate = y_train.iloc[val_idx].mean()
        print(
            f"Fold {fold}: train={len(tr_idx)}, val={len(val_idx)}, "
            f"val survival rate={val_rate:.4f}"
        )


if __name__ == "__main__":
    main()
