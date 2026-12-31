"""Pytest tests for src/leakage_checker.py."""

import pandas as pd
import pytest

from src.config import TARGET_COL
from src.explore import load_data
from src.leakage_checker import find_suspicious_features


def test_flags_titanic_alive_column():
    df = load_data()
    findings = find_suspicious_features(df, target_col=TARGET_COL)
    flagged_names = {item["feature"] for item in findings}

    assert "alive" in flagged_names
    for clean_col in ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]:
        assert clean_col not in flagged_names


def test_flags_high_correlation_numeric_feature():
    df = pd.DataFrame(
        {
            "survived": [0, 1, 0, 1, 0, 1, 0, 1],
            "leaked_num": [0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0],
            "clean_num": [22, 35, 41, 29, 55, 19, 31, 48],
        }
    )
    findings = find_suspicious_features(df, target_col="survived")
    flagged = {item["feature"]: item for item in findings}

    assert "leaked_num" in flagged
    assert flagged["leaked_num"]["check"] == "high_target_correlation"
    assert flagged["leaked_num"]["score"] == 1.0
    assert "clean_num" not in flagged


def test_flags_near_perfect_categorical_feature():
    df = pd.DataFrame(
        {
            "survived": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1] * 2,
            "status_text": ["dead", "dead", "live", "live", "dead", "live", "dead", "live", "dead", "live"] * 2,
        }
    )
    findings = find_suspicious_features(df, target_col="survived")
    assert len(findings) == 1
    assert findings[0]["feature"] == "status_text"
    assert findings[0]["check"] == "near_perfect_category_mapping"
    assert findings[0]["score"] == 1.0


def test_does_not_flag_weak_features():
    df = pd.DataFrame(
        {
            "survived": [0, 1, 0, 1, 0, 1, 0, 1],
            "group": ["A", "A", "B", "B", "A", "A", "B", "B"],
            "age": [20, 21, 30, 31, 40, 41, 50, 51],
        }
    )
    findings = find_suspicious_features(df, target_col="survived")
    assert findings == []


def test_ignores_constant_and_all_nan_columns():
    df = pd.DataFrame(
        {
            "survived": [0, 1, 0, 1],
            "constant_num": [7, 7, 7, 7],
            "constant_cat": ["x", "x", "x", "x"],
            "all_nan": [None, None, None, None],
        }
    )
    findings = find_suspicious_features(df, target_col="survived")
    assert findings == []


def test_ignores_high_cardinality_id_column():
    df = pd.DataFrame(
        {
            "survived": [0, 1] * 15,
            "passenger_id": [f"ID_{i}" for i in range(30)],
        }
    )
    findings = find_suspicious_features(df, target_col="survived", max_categories=20)
    assert findings == []


def test_missing_target_raises_value_error():
    df = pd.DataFrame({"pclass": [1, 2, 3], "age": [20, 30, 40]})
    with pytest.raises(ValueError, match="not found"):
        find_suspicious_features(df, target_col="survived")
