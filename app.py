import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | Credit Risk Scorecard",
    page_icon="🔍",
    layout="wide"
)

# ---------------------------------------------------------
# 2. Train Scorecard (Cached)
# ---------------------------------------------------------
@st.cache_resource
def train_scorecard():
    np.random.seed(42)
    n = 2000
    age = np.random.randint(18, 70, n)
    income = np.random.normal(24000, 11000, n).clip(3500, 120000)
    loan_amount = np.random.normal(110000, 45000, n).clip(10000, 500000)
    term = np.random.choice([12, 24, 36, 48, 60], n)
    emp_years = np.random.randint(0, 30, n)
    delinquencies = np.random.poisson(0.6, n)
    dti = np.random.uniform(0.05, 0.85, n)
    utilization = np.random.uniform(0.0, 1.0, n)

    # Realistic SA retail default logic
    logit = (
        -2.1
        + 0.45 * (dti - 0.4)
        + 0.65 * (utilization - 0.5)
        + 0.55 * delinquencies
        - 0.025 * (emp_years - 5)
        - 0.000012 * (income - 24000)
        + 0.000003 * (loan_amount - 110000)
        + np.random.normal(0, 0.45, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    default = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "loan_amount": loan_amount,
        "term": term,
        "emp_years": emp_years,
        "delinquencies": delinquencies,
        "dti": dti,
        "utilization": utilization,
        "default": default,
    })

    X = df.drop("default", axis=1)
    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    binning_rules = {}
    X_train_woe = pd.DataFrame(index=X_train.index)
    X_test_woe = pd.DataFrame(index=X_test.index)

    total_good = (y_train == 0).sum()
    total_bad = (y_train == 1).sum()

    for col in X.columns:
        bins = pd.qcut(X_train[col], q=5, duplicates="drop", retbins=True)[1]
        train_bin = pd.cut(X_train[col], bins=bins, include_lowest=True)
        test_bin = pd.cut(X_test[col], bins=bins, include_lowest=True)

        woe_map = {}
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
    gini = 2 * auc - 1

    # KS statistic
    df_eval = pd.DataFrame({"y": y_test.values, "p": y_prob})
    df_eval = df_eval.sort_values("p", ascending=False)
    df_eval["cum_bad"] = (df_eval["y"] == 1).cumsum() / df_eval["y"].sum()
    df_eval["cum_good"] = (df_eval["y"] == 0).cumsum() / (df_eval["y"] == 0).sum()
    ks = (df_eval["cum_bad"] - df_eval["cum_good"]).abs().max()

    return lr, binning_rules, auc, gini, ks, X_train_woe


lr, binning_rules, auc, gini, ks, background_woe = train_scorecard()

# ---------------------------------------------------------
# 3. Sidebar Documentation
# ---------------------------------------------------------
with st.sidebar:
    st.header("About ScoreLens")
    st.markdown(
        """
        **ScoreLens** is an explainable credit risk scorecard.
        
        - **Model:** WoE + Logistic Regression  
        - **Scale:** 300 – 850  
        - **Explainability:** Linear SHAP equivalent  
        - **Context:** Adapted to SA NCA affordability checks
        """
    )
    st.divider()
    st.subheader("Model Performance")
    st.metric("Test ROC-AUC", f"{auc:.3f}")
    st.metric("Gini Coefficient", f"{gini:.3f}")
    st.metric("KS Statistic", f"{ks:.3f}")
    st.divider()
    st.caption("⚠️ Demo trained on synthetic data. Real bureau data is protected under NCA/POPIA.")

# ---------------------------------------------------------
# 4. Main Header
# ---------------------------------------------------------
st.title("ScoreLens")
st.caption("Explainable Credit Risk Scorecard | WoE + Logistic Regression | NCA-Aware Policy Checks")

# ---------------------------------------------------------
# 5. Applicant Input Form
# ---------------------------------------------------------
with st.form("applicant_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 80, 32)
        income = st.number_input("Monthly Income (R)", 0, 300000, 18500, step=500)
        loan_amount = st.number_input("Loan Amount (R)", 0, 2000000, 120000, step=1000)
        term = st.number_input("Loan Term (months)", 6, 60, 36)
    with col2:
        emp_years = st.number_input("Employment Years", 0, 40, 4)
        delinquencies = st.number_input("Past Delinquencies", 0, 10, 0)
        dti = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, 0.01)
        utilization = st.slider("Credit Utilization", 0.0, 1.0, 0.60, 0.01)

    submitted = st.form_submit_button("Calculate Score", use_container_width=True)

# ---------------------------------------------------------
# 6. Prediction, Policy Overrides & Explanation
# ---------------------------------------------------------
if submitted:
    input_df = pd.DataFrame([{
        "age": age,
        "income": income,
        "loan_amount": loan_amount,
        "term": term,
        "emp_years": emp_years,
        "delinquencies": delinquencies,
        "dti": dti,
        "utilization": utilization,
    }])

    input_woe = pd.DataFrame(index=[0])
    for col in input_df.columns:
        bins = binning_rules[col]["bins"]
        wmap = binning_rules[col]["woe_map"]
        bin_label = pd.cut(input_df[col], bins=bins, include_lowest=True).iloc[0]
        input_woe[col] = wmap.get(bin_label, 0.0)

    input_woe = input_woe.fillna(0.0).astype(float)

    prob = lr.predict_proba(input_woe)[0, 1]
    score = int(600 - 50 * np.log(max(prob, 1e-6) / max(1 - prob, 1e-6)))
    score = max(300, min(850, score))

    # NCA-style Policy Overrides
    flags = []
    if dti > 0.45:
        flags.append("High Debt-to-Income (>45%) — NCA Affordability Flag")
    if delinquencies >= 2:
        flags.append("2+ Past Delinquencies — Policy Review Required")
    if utilization > 0.85:
        flags.append("Credit Utilization >85% — Over-indebtedness Risk")
    if emp_years == 0 and income < 10000:
        flags.append("Unemployed / Low Income — Affordability Decline")

    # Decision recommendation
    if score >= 650 and not flags:
        decision = "APPROVE"
        decision_color = "green"
    elif score >= 580 and len(flags) <= 1:
        decision = "MANUAL REVIEW"
        decision_color = "orange"
    else:
        decision = "DECLINE"
        decision_color = "red"

    st.divider()

    # Top Metrics Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Credit Score", f"{score} / 850")
    c2.metric("Default Probability", f"{prob:.1%}")
    c3.metric("Risk Level", "Low" if prob < 0.2 else ("Medium" if prob < 0.5 else "High"))
    c4.markdown(
        f"**Decision:**<br><span style='color:{decision_color}; font-size:20px; font-weight:bold;'>{decision}</span>",
        unsafe_allow_html=True
    )

    # Affordability Surplus
    monthly_repayment = loan_amount / max(term, 1)
    surplus = income * (1 - dti) - monthly_repayment
    st.info(f"**Estimated Monthly Surplus:** R {surplus:,.0f}  |  **Indicative Monthly Instalment:** R {monthly_repayment:,.0f}")

    # Policy Flags
    if flags:
        st.warning("**Policy Override Flags Triggered:**\n- " + "\n- ".join(flags))

    # Factor Breakdown (Linear SHAP equivalent)
    st.subheader("Why this score? (Factor Breakdown)")
    coefs = lr.coef_[0]
    x_val = input_woe.iloc[0].values
    x_mean = background_woe.mean().values
    shap_vals = coefs * (x_val - x_mean)

    contrib = pd.Series(shap_vals, index=input_woe.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in contrib.values]
    ax.barh(contrib.index, contrib.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to Default Log-Odds (Red = Higher Risk, Green = Lower Risk)")
    st.pyplot(fig)

st.divider()
st.caption(
    f"ScoreLens | Model trained on synthetic SA-style data | Test AUC: {auc:.2f} | Gini: {gini:.2f} | KS: {ks:.2f}"
)
