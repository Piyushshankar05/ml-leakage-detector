"""Shared configuration constants for ml-leakage-detector."""

from pathlib import Path

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "titanic.csv"

TARGET_COL = "survived"
