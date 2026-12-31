"""Interactive Streamlit web app for ml-leakage-detector."""

import pandas as pd
import streamlit as st

from src.config import DATA_PATH, RANDOM_SEED, TARGET_COL
from src.explore import load_data
from src.pipeline import (
    CATEGORICAL_FEATURES,
    EXCLUDED_COLUMNS,
    N_SPLITS,
    NUMERIC_FEATURES,
    TEST_SIZE,
    build_preprocessor,
    get_cv,
    split_data,
)
from src.compare import build_comparison_tables
from src.leakage_checker import find_suspicious_features
from src.train_clean import train_and_evaluate_clean
from src.train_leaky import run_leaky_target_column, run_leaky_target_encoding

st.set_page_config(
    page_title="ML Leakage Detector",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 ML Leakage Detector — Titanic")
st.caption(
    "Step-by-step demo showing how data leakage inflates model scores and how to prevent it."
)

df = load_data(DATA_PATH)

st.header("Step 1: Load & Explore the Dataset")

# KPI metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows (Passengers)", df.shape[0])
col2.metric("Columns (Features + Target)", df.shape[1])
col3.metric("Columns with Missing Values", int((df.isna().sum() > 0).sum()))
survived_pct = round(df[TARGET_COL].mean() * 100, 2)
col4.metric("Survived Rate (%)", f"{survived_pct}%")

# Preview
st.subheader("Dataset Preview (First 10 Rows)")
st.dataframe(df.head(10), width="stretch")

# Columns and types
left, right = st.columns(2)

with left:
    st.subheader("Missing Values")
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    missing_df = pd.DataFrame(
        {"Missing Count": missing_count, "Missing %": missing_pct}
    )
    missing_only = missing_df[missing_df["Missing Count"] > 0].sort_values(
        "Missing Count", ascending=False
    )
    st.dataframe(missing_only, width="stretch")
    st.bar_chart(missing_only["Missing Count"])

with right:
    st.subheader(f"Class Balance (`{TARGET_COL}`)")
    counts = df[TARGET_COL].value_counts().sort_index()
    pcts = (df[TARGET_COL].value_counts(normalize=True).sort_index() * 100).round(2)
    balance_df = pd.DataFrame(
        {
            "Label": ["0 — Did Not Survive", "1 — Survived"],
            "Count": counts.values,
            "Percent %": pcts.values,
        }
    ).set_index("Label")
    st.dataframe(balance_df, width="stretch")
    st.bar_chart(balance_df["Count"])

st.subheader("Column Data Types")
dtypes_df = pd.DataFrame(
    {"Column": df.columns, "Data Type": df.dtypes.astype(str).values, "Unique Values": df.nunique().values}
)
st.dataframe(dtypes_df, width="stretch", hide_index=True)

st.divider()
st.header("Step 2: Leak-Free Pipeline & Stratified Split")

st.markdown(
    f"**Rule:** Hamesha **train/test split pehle** karo (`test_size={TEST_SIZE}`, "
    f"`stratify=y`, `random_state={RANDOM_SEED}`), aur preprocessing (`SimpleImputer`, "
    "`StandardScaler`, `OneHotEncoder`) sirf `Pipeline` / `ColumnTransformer` ke andar rakho."
)

# Feature selection summary
f_left, f_right = st.columns(2)
with f_left:
    st.subheader("Selected Clean Features")
    st.write(f"**Numeric ({len(NUMERIC_FEATURES)}):**", ", ".join(f"`{c}`" for c in NUMERIC_FEATURES))
    st.write(f"**Categorical ({len(CATEGORICAL_FEATURES)}):**", ", ".join(f"`{c}`" for c in CATEGORICAL_FEATURES))

with f_right:
    st.subheader("Excluded Columns")
    excluded_df = pd.DataFrame(
        [{"Column": k, "Reason": v} for k, v in EXCLUDED_COLUMNS.items()]
    )
    st.dataframe(excluded_df, width="stretch", hide_index=True)

# Train / Test split summary
X_train, X_test, y_train, y_test = split_data(df)
s1, s2, s3, s4 = st.columns(4)
s1.metric("Train Rows (80%)", X_train.shape[0])
s2.metric("Train Survival %", f"{y_train.mean() * 100:.2f}%")
s3.metric("Test Rows (20%)", X_test.shape[0])
s4.metric("Test Survival %", f"{y_test.mean() * 100:.2f}%")

# Preprocessor fitted on X_train only
preprocessor = build_preprocessor()
X_train_processed = preprocessor.fit_transform(X_train)
feature_names = list(preprocessor.get_feature_names_out())

st.subheader("Preprocessing Inside `ColumnTransformer` (fitted on `X_train` only)")
st.write(
    f"Raw `{X_train.shape[1]}` columns → Transformed **`{X_train_processed.shape[1]}`** numeric features "
    f"(shape: `{X_train_processed.shape}`)"
)
st.code("\n".join(feature_names), language="text")

# Stratified K-Fold preview
st.subheader(f"Stratified {N_SPLITS}-Fold Cross-Validation Preview (on `X_train`)")
cv = get_cv()
cv_rows = []
for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
    cv_rows.append(
        {
            "Fold": fold,
            "Train Rows": len(tr_idx),
            "Val Rows": len(val_idx),
            "Val Survival %": round(float(y_train.iloc[val_idx].mean() * 100), 2),
        }
    )
st.dataframe(pd.DataFrame(cv_rows), width="stretch", hide_index=True)

st.divider()
st.header("Step 3: Clean Model Training (Logistic Regression & Random Forest)")

@st.cache_data
def _run_clean_models(data: pd.DataFrame):
    return train_and_evaluate_clean(data)

cv_results_df, test_results_df = _run_clean_models(df)

m_left, m_right = st.columns(2)
with m_left:
    st.subheader("5-Fold Stratified CV (Mean on `X_train`)")
    st.dataframe(cv_results_df.drop(columns=["version"]), width="stretch", hide_index=True)

with m_right:
    st.subheader("Hold-out Test Set (`X_test`)")
    st.dataframe(test_results_df.drop(columns=["version"]), width="stretch", hide_index=True)

st.subheader("Test Set Scores Comparison (Clean Models)")
chart_df = test_results_df.set_index("model")[["accuracy", "precision", "recall", "f1"]]
st.bar_chart(chart_df)

st.divider()
st.header("Step 4: Intentional Data Leakage Demos")
st.warning(
    "⚠️ **INTENTIONAL MISTAKES:** Ye dono examples jaan-bujhkar galat banaye gaye hain "
    "taaki hum dekh sakein ki data leakage model scores ko kaise affect karta hai."
)

@st.cache_data
def _run_leaky_models(data: pd.DataFrame):
    cv1, test1 = run_leaky_target_encoding(data)
    cv2, test2 = run_leaky_target_column(data)
    return cv1, test1, cv2, test2

leaky_cv1, leaky_test1, leaky_cv2, leaky_test2 = _run_leaky_models(df)

l_left, l_right = st.columns(2)
with l_left:
    st.subheader("Leakage #1: Target Encoding Before Split")
    st.caption("`sex` aur `embarked` ka survival mean poore data (train+test) se split ke pehle nikala.")
    st.dataframe(leaky_test1.drop(columns=["version"]), width="stretch", hide_index=True)

with l_right:
    st.subheader("Leakage #2: Answer Column (`alive`) Included")
    st.caption("`alive` (`yes`/`no`) seedha `survived` ki copy hai — model cheat kar raha hai!")
    st.dataframe(leaky_test2.drop(columns=["version"]), width="stretch", hide_index=True)

st.divider()
st.header("Step 5: Clean vs Leaky Comparison Table")

@st.cache_data
def _run_comparison(data: pd.DataFrame):
    return build_comparison_tables(data)

cv_comp_df, test_comp_df = _run_comparison(df)

tab_test, tab_cv = st.tabs(["Hold-out Test Set", "5-Fold Stratified CV (Mean)"])

with tab_test:
    st.dataframe(test_comp_df, width="stretch", hide_index=True)
    chart_test = test_comp_df.copy()
    chart_test["run"] = chart_test["model"] + " | " + chart_test["version"].str.replace(" (INTENTIONAL)", "", regex=False)
    st.bar_chart(chart_test.set_index("run")[["accuracy", "precision", "recall", "f1"]])

with tab_cv:
    st.dataframe(cv_comp_df, width="stretch", hide_index=True)
    chart_cv = cv_comp_df.copy()
    chart_cv["run"] = chart_cv["model"] + " | " + chart_cv["version"].str.replace(" (INTENTIONAL)", "", regex=False)
    st.bar_chart(chart_cv.set_index("run")[["accuracy", "precision", "recall", "f1"]])

st.caption(
    "Real observation: Target encoding before split on low-cardinality columns (`sex`, `embarked`) "
    "causes only a small difference here (RF CV +0.0057 acc, LR Test -0.0056 acc), "
    "while including the answer column (`alive`) inflates every metric to 1.0000."
)

st.divider()
st.header("Step 6: Automatic Suspicious Feature Checker")

threshold = st.slider(
    "Suspicion Threshold (correlation & category purity)",
    min_value=0.70,
    max_value=1.00,
    value=0.95,
    step=0.05,
)

findings = find_suspicious_features(
    df,
    target_col=TARGET_COL,
    corr_threshold=threshold,
    purity_threshold=threshold,
)

if findings:
    st.error(f"🚨 {len(findings)} suspicious feature(s) flagged at threshold {threshold:.2f}!")
    st.dataframe(pd.DataFrame(findings), width="stretch", hide_index=True)
else:
    st.success(f"✅ No suspicious features flagged at threshold {threshold:.2f}.")

st.caption(
    "Tip: Slider ko 0.75 par la kar dekho — `sex` aur `who` jaise strong (but NOT leaky) "
    "features bhi highlight honge. Isliye checker ek warning tool hai, final decision domain knowledge se lo!"
)
