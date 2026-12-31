"""Step 3: Train Logistic Regression and Random Forest with the clean pipeline."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_validate

from src.config import RANDOM_SEED
from src.explore import load_data
from src.pipeline import build_pipeline, get_cv, split_data

SCORING = ["accuracy", "precision", "recall", "f1"]


def get_models(random_state: int = RANDOM_SEED) -> dict:
    """Return the two baseline classifiers with a fixed random seed."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state
        ),
    }


def evaluate_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 score."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def train_and_evaluate_clean(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run stratified CV and test-set evaluation for clean pipelines.

    Returns:
        (cv_results_df, test_results_df)
    """
    if df is None:
        df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)
    cv = get_cv()

    cv_rows = []
    test_rows = []

    for name, model in get_models().items():
        pipe = build_pipeline(model)

        # 1. Stratified 5-fold CV on training data only
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        cv_rows.append(
            {
                "version": "Clean Pipeline",
                "model": name,
                "accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
                "precision": round(float(cv_scores["test_precision"].mean()), 4),
                "recall": round(float(cv_scores["test_recall"].mean()), 4),
                "f1": round(float(cv_scores["test_f1"].mean()), 4),
            }
        )

        # 2. Fit on full X_train, evaluate once on unseen X_test
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = evaluate_metrics(y_test, y_pred)
        test_rows.append({"version": "Clean Pipeline", "model": name, **metrics})

    return pd.DataFrame(cv_rows), pd.DataFrame(test_rows)


def main() -> None:
    cv_df, test_df = train_and_evaluate_clean()

    print("=== Clean Pipeline: 5-Fold Stratified CV (Mean on X_train) ===")
    print(cv_df.to_string(index=False))

    print("\n=== Clean Pipeline: Hold-out Test Set (X_test) ===")
    print(test_df.to_string(index=False))


if __name__ == "__main__":
    main()
