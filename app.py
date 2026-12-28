import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Credit Scorecard", layout="wide")

# ---------------------------------------------------------
# 1. Generate realistic synthetic credit data & train model
# ---------------------------------------------------------
@st.cache_resource
def train_scorecard():
    np.random.seed(42)
    n = 1500
    age = np.random.randint(18, 70, n)
    income = np.random.normal(25000, 10000, n).clip(3000, 100000)
    loan_amount = np.random.normal(120000, 50000, n).clip(10000, 500000)
    term = np.random.choice([12, 24, 36, 48, 60], n)
    emp_years = np.random.randint(0, 30, n)
    delinquencies = np.random.poisson(0.5, n)
    dti = np.random.uniform(0.05, 0.85, n)
    utilization = np.random.uniform(0.0, 1.0, n)

    # Synthetic default logic
    logit = (
        -2.0
        + 0.4 * (dti - 0.4)
        + 0.6 * (utilization - 0.5)
        + 0.5 * delinquencies
        - 0.02 * (emp_years - 5)
        - 0.00001 * (income - 25000)
        + 0.000002 * (loan_amount - 100000)
        + np.random.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    default = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age, "income": income, "loan_amount": loan_amount,
        "term": term, "emp_years": emp_years, "delinquencies": delinquencies,
        "dti": dti, "utilization": utilization, "default": default
    })

    X = df.drop("default", axis=1)
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Simple WoE-like quantile binning for demonstration
    binning_rules = {}
    X_train_woe = pd.DataFrame(index=X_train.index)
    X_test_woe = pd.DataFrame(index=X_test.index)

    for col in X.columns:
        bins = pd.qcut(X_train[col], q=5, duplicates='drop', retbins=True)[1]
        train_bin = pd.cut(X_train[col], bins=bins, include_lowest=True)
        test_bin = pd.cut(X_test[col], bins=bins, include_lowest=True)

        woe_map = {}
        total_good = (y_train == 0).sum()
        total_bad = (y_train == 1).sum()

        for b in train_bin.cat.categories:
            mask = train_bin == b
            good = ((y_train == 0) & mask).sum()
            bad = ((y_train == 1) & mask).sum()
            if good > 0 and bad > 0:
                woe_map[b] = np.log((good / total_good) / (bad / total_bad))
            else:
                woe_map[b] = 0.0

             X_train_woe[col] = train_bin.map(woe_map).astype(float)
        X_test_woe[col] = test_bin.map(woe_map).astype(float)
        binning_rules[col] = {"bins": bins, "woe_map": woe_map}

    X_train_woe = X_train_woe.fillna(0.0)
    X_test_woe = X_test_woe.fillna(0.0)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_woe, y_train)

    y_prob = lr.predict_proba(X_test_woe)[:, 1]
    
    auc = roc_auc_score(y_test, y_prob)

    return lr, binning_rules, auc, X_train_woe

lr, binning_rules, auc, background_woe = train_scorecard()

# ---------------------------------------------------------
# 2. UI Header
# ---------------------------------------------------------
st.title("Credit Default Scorecard")
st.caption("WoE + Logistic Regression | Explainable Credit Risk Assessment")

# ---------------------------------------------------------
# 3. Input Form
# ---------------------------------------------------------
with st.form("applicant_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 80, 32)
        income = st.number_input("Monthly Income (R)", 0, 200000, 18500)
        loan_amount = st.number_input("Loan Amount (R)", 0, 2000000, 120000)
        term = st.number_input("Loan Term (months)", 6, 60, 36)
    with col2:
        emp_years = st.number_input("Employment Years", 0, 40, 4)
        delinquencies = st.number_input("Past Delinquencies", 0, 10, 0)
        dti = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35)
        utilization = st.slider("Credit Utilization", 0.0, 1.0, 0.60)

    submitted = st.form_submit_button("Calculate Score")

# ---------------------------------------------------------
# 4. Prediction & SHAP Explanation
# ---------------------------------------------------------
if submitted:
    input_df = pd.DataFrame([{
        "age": age, "income": income, "loan_amount": loan_amount,
        "term": term, "emp_years": emp_years, "delinquencies": delinquencies,
        "dti": dti, "utilization": utilization
    }])

    input_woe = pd.DataFrame(index=[0])
    for col in input_df.columns:
        bins = binning_rules[col]["bins"]
        wmap = binning_rules[col]["woe_map"]
        bin_label = pd.cut(input_df[col], bins=bins, include_lowest=True).iloc[0]
        input_woe[col] = wmap.get(bin_label, 0.0)

    prob = lr.predict_proba(input_woe)[0, 1]
    score = int(600 - 50 * np.log(max(prob, 1e-6) / max(1 - prob, 1e-6)))
    score = max(300, min(850, score))

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Credit Score", score)
    c2.metric("Default Probability", f"{prob:.1%}")
    risk = "Low" if prob < 0.2 else ("Medium" if prob < 0.5 else "High")
    c3.metric("Risk Level", risk)

    st.subheader("Why this score? (Factor Breakdown)")
    explainer = shap.LinearExplainer(lr, background_woe)
    shap_values = explainer.shap_values(input_woe)

    fig, ax = plt.subplots(figsize=(8, 4))
    shap.plots.bar(shap_values[0], show=False)
    st.pyplot(fig)

st.divider()
st.caption(f"Model trained on synthetic data | Test AUC: {auc:.2f} | WoE + Logistic Regression")
