# ml-leakage-detector

A beginner-friendly Python project built with **pandas** and **scikit-learn** on the Titanic dataset to demonstrate **how data leakage inflates model scores** and **how to prevent it**.

Includes an interactive **Streamlit** dashboard so you can explore every step in your browser.

---

## What is Data Leakage?

Think of training a machine learning model like preparing a student for an exam:

- **Clean Pipeline (Honest student):** Splits the data first, fits preprocessing only on the training set, and never peeks at the test set or answer column.
- **Data Leakage (Paper leak / cheating):** Accidentally gives the model information from the test set or a column that directly reveals the target (`survived`). Scores look great (sometimes `1.0000`!), but the model fails on real unseen data.

---

## Project Structure

```text
ml-leakage-detector/
├── data/
│   └── titanic.csv              # Titanic dataset (891 rows, 15 columns)
├── src/
│   ├── __init__.py
│   ├── config.py                # Shared constants (RANDOM_SEED = 42, paths, TARGET_COL)
│   ├── explore.py               # Step 1: Load & explore data
│   ├── pipeline.py              # Step 2: Leak-free split, ColumnTransformer, Pipeline, StratifiedKFold
│   ├── train_clean.py           # Step 3: Train Logistic Regression & Random Forest (clean)
│   ├── train_leaky.py           # Step 4: Two INTENTIONAL leakage demos
│   ├── compare.py               # Step 5: Side-by-side comparison table with deltas
│   └── leakage_checker.py       # Step 6: Automatic suspicious feature checker
├── tests/
│   └── test_leakage_checker.py  # Pytest unit tests (7 tests)
├── app.py                       # Interactive Streamlit web dashboard
├── pyproject.toml               # Pytest configuration
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## Dataset Source

- **Dataset:** RMS Titanic passenger records (`891` rows, `15` columns)
- **Target column:** `survived` (`0` = did not survive: 549 rows / `61.62%`, `1` = survived: 342 rows / `38.38%`)
- **Missing values:** `deck` (`688` / `77.22%`), `age` (`177` / `19.87%`), `embarked` (`2` / `0.22%`), `embark_town` (`2` / `0.22%`)
- **Source:** Downloaded from [seaborn-data](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv) and saved locally at `data/titanic.csv`.

---

## Setup

```powershell
cd ml-leakage-detector
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

*(If you use `uv`: `uv venv .venv && uv pip install --python .venv\Scripts\python.exe -r requirements.txt`)*

---

## How to Run

### Option A: Interactive Web App (Browser)
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Then open `http://localhost:8501` in your browser.

### Option B: Run Each Step in Terminal
```powershell
.\.venv\Scripts\python.exe -m src.explore          # Step 1: Data exploration
.\.venv\Scripts\python.exe -m src.pipeline         # Step 2: Clean split + Pipeline + CV
.\.venv\Scripts\python.exe -m src.train_clean      # Step 3: Clean LR & RF models
.\.venv\Scripts\python.exe -m src.train_leaky      # Step 4: Intentional leakage demos
.\.venv\Scripts\python.exe -m src.compare          # Step 5: Clean vs Leaky comparison table
.\.venv\Scripts\python.exe -m src.leakage_checker  # Step 6: Suspicious feature check
.\.venv\Scripts\pytest.exe -v                      # Step 6: Run unit tests
```

---

## Real Results (`RANDOM_SEED = 42`)

### 5-Fold Stratified Cross-Validation (Mean on `X_train`)

| Version | Model | Accuracy | Precision | Recall | F1 | Acc Diff | F1 Diff |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean Pipeline | Logistic Regression | `0.7963` | `0.7531` | `0.7034` | `0.7260` | `0.0000` | `0.0000` |
| Clean Pipeline | Random Forest | `0.8005` | `0.7511` | `0.7215` | `0.7352` | `0.0000` | `0.0000` |
| Leaky #1: Target Enc Before Split (INTENTIONAL) | Logistic Regression | `0.7949` | `0.7512` | `0.7034` | `0.7249` | `-0.0014` | `-0.0011` |
| Leaky #1: Target Enc Before Split (INTENTIONAL) | Random Forest | `0.8062` | `0.7572` | `0.7325` | `0.7438` | `+0.0057` | `+0.0086` |
| Leaky #2: `'alive'` Column Included (INTENTIONAL) | Logistic Regression | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `+0.2037` | `+0.2740` |
| Leaky #2: `'alive'` Column Included (INTENTIONAL) | Random Forest | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `+0.1995` | `+0.2648` |

### Hold-out Test Set (`X_test`)

| Version | Model | Accuracy | Precision | Recall | F1 | Acc Diff | F1 Diff |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean Pipeline | Logistic Regression | `0.8045` | `0.7931` | `0.6667` | `0.7244` | `0.0000` | `0.0000` |
| Clean Pipeline | Random Forest | `0.8156` | `0.8000` | `0.6957` | `0.7442` | `0.0000` | `0.0000` |
| Leaky #1: Target Enc Before Split (INTENTIONAL) | Logistic Regression | `0.7989` | `0.7797` | `0.6667` | `0.7188` | `-0.0056` | `-0.0056` |
| Leaky #1: Target Enc Before Split (INTENTIONAL) | Random Forest | `0.8101` | `0.7869` | `0.6957` | `0.7385` | `-0.0055` | `-0.0057` |
| Leaky #2: `'alive'` Column Included (INTENTIONAL) | Logistic Regression | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `+0.1955` | `+0.2756` |
| Leaky #2: `'alive'` Column Included (INTENTIONAL) | Random Forest | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `+0.1844` | `+0.2558` |

### Honest Takeaway
- **Target encoding before split (`sex`, `embarked`)** caused only a **small change** here (Random Forest CV `+0.0057` accuracy, Test `-0.0055`) because those columns have very few unique categories. On high-cardinality columns (IDs, zip codes, rare categories), the same mistake causes severe fake inflation.
- **Including `alive`** (a text copy of `survived`) inflated **every metric to `1.0000`**, giving a fake `~+18% to +20%` accuracy boost.

---

## Suspicious Feature Checker

`src/leakage_checker.py` checks two data-driven signals (without hardcoding column names):
1. Numeric/boolean absolute Pearson correlation with `target_col` (`>= 0.95` default).
2. Low-cardinality categorical majority-class purity (`>= 0.95` default, skipping constant, all-NaN, and high-cardinality ID-like columns).

On the Titanic dataset, it flags:
- **`alive`** (`near_perfect_category_mapping`, score `1.0000`)

All 7 unit tests in `tests/test_leakage_checker.py` pass (`pytest -v`).

---

## How to Prevent Data Leakage
1. Always run `train_test_split` **before** any imputation, scaling, encoding, or feature engineering that learns from data.
2. Put all preprocessing inside a scikit-learn `Pipeline` / `ColumnTransformer`.
3. Use `StratifiedKFold` for imbalanced classification tasks.
4. Be suspicious of "too good to be true" scores (like `1.0000`) and run feature leakage checks before trusting results.
