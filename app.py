import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import io

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | Credit Risk Scorecard",
    page_icon="🔍",
    layout="wide"
)

# ---------------------------------------------------------
# 2. Train Scorecard & Compute IV / Bins (Cached)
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
    iv_summary = {}
    X_train_woe = pd.DataFrame(index=X_train.index)
    X_test_woe = pd.DataFrame(index=X_test.index)

    total_good = (y_train == 0).sum()
    total_bad = (y_train == 1).sum()

    for col in X.columns:
        bins = pd.qcut(X_train[col], q=5, duplicates="drop", retbins=True)[1]
        train_bin = pd.cut(X_train[col], bins=bins, include_lowest=True)
        test_bin = pd.cut(X_test[col], bins=bins, include_lowest=True)

        woe_map = {}
        iv = 0.0
        for b in train_bin.cat.categories:
            mask = train_bin == b
            good = ((y_train == 0) & mask).sum()
            bad = ((y_train == 1) & mask).sum()
            if good > 0 and bad > 0:
                woe = np.log((good / total_good) / (bad / total_bad))
                woe_map[b] = woe
                iv += (good / total_good - bad / total_bad) * woe
            else:
                woe_map[b] = 0.0

        X_train_woe[col] = train_bin.map(woe_map).astype(float)
        X_test_woe[col] = test_bin.map(woe_map).astype(float)
        binning_rules[col] = {"bins": bins, "woe_map": woe_map}
        iv_summary[col] = abs(iv)

    X_train_woe = X_train_woe.fillna(0.0)
    X_test_woe = X_test_woe.fillna(0.0)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_woe, y_train)

    y_prob = lr.predict_proba(X_test_woe)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    gini = 2 * auc - 1

    df_eval = pd.DataFrame({"y": y_test.values, "p": y_prob})
    df_eval = df_eval.sort_values("p", ascending=False)
    df_eval["cum_bad"] = (df_eval["y"] == 1).cumsum() / df_eval["y"].sum()
    df_eval["cum_good"] = (df_eval["y"] == 0).cumsum() / (df_eval["y"] == 0).sum()
    ks = (df_eval["cum_bad"] - df_eval["cum_good"]).abs().max()

    # Training score distribution for histogram
    train_scores = []
    for _, row in X_train_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        train_scores.append(max(300, min(850, s)))
    train_scores = np.array(train_scores)

    return lr, binning_rules, auc, gini, ks, X_train_woe, iv_summary, train_scores, X_test


lr, binning_rules, auc, gini, ks, background_woe, iv_summary, train_scores, X_test = train_scorecard()


def score_applicant(input_dict):
    input_df = pd.DataFrame([input_dict])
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
    return score, prob, input_woe


def policy_check(d, score):
    flags = []
    if d["dti"] > 0.45:
        flags.append("High Debt-to-Income (>45%) — NCA Affordability Flag")
    if d["delinquencies"] >= 2:
        flags.append("2+ Past Delinquencies — Policy Review Required")
    if d["utilization"] > 0.85:
        flags.append("Credit Utilization >85% — Over-indebtedness Risk")
    if d["emp_years"] == 0 and d["income"] < 10000:
        flags.append("Unemployed / Low Income — Affordability Decline")

    if score >= 650 and not flags:
        decision = "APPROVE"
    elif score >= 580 and len(flags) <= 1:
        decision = "MANUAL REVIEW"
    else:
        decision = "DECLINE"
    return decision, flags


# ---------------------------------------------------------
# 3. Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.header("About ScoreLens")
    st.markdown(
        """
        **ScoreLens** is an explainable credit risk scorecard.
        - **Model:** WoE + Logistic Regression
        - **Scale:** 300 – 850
        - **Explainability:** Linear SHAP equivalent
        - **Context:** SA NCA affordability checks
        """
    )
    st.divider()
    st.subheader("Model Performance")
    st.metric("Test ROC-AUC", f"{auc:.3f}")
    st.metric("Gini Coefficient", f"{gini:.3f}")
    st.metric("KS Statistic", f"{ks:.3f}")
    st.divider()
    st.caption("⚠️ Demo trained on synthetic SA-style data. Real bureau data is protected under NCA/POPIA.")

# ---------------------------------------------------------
# 4. Main Header & DROP-DOWN MENU
# ---------------------------------------------------------
st.title("ScoreLens")
st.caption("Explainable Credit Risk Scorecard | WoE + Logistic Regression | NCA-Aware")

menu = st.selectbox(
    "Select Module",
    [
        "Single Applicant Scoring",
        "Batch CSV Scoring",
        "WoE / IV Feature Table",
        "Threshold & Portfolio Simulator",
        "Model Monitoring (PSI)"
    ]
)

# =========================================================
# MODULE 1: Single Applicant Scoring
# =========================================================
if menu == "Single Applicant Scoring":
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

    if submitted:
        data = {
            "age": age, "income": income, "loan_amount": loan_amount,
            "term": term, "emp_years": emp_years, "delinquencies": delinquencies,
            "dti": dti, "utilization": utilization
        }
        score, prob, input_woe = score_applicant(data)
        decision, flags = policy_check(data, score)

        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Credit Score", f"{score} / 850")
        c2.metric("Default Probability", f"{prob:.1%}")
        c3.metric("Risk Level", "Low" if prob < 0.2 else ("Medium" if prob < 0.5 else "High"))
        color = "green" if decision == "APPROVE" else ("orange" if decision == "MANUAL REVIEW" else "red")
        c4.markdown(f"**Decision:**<br><span style='color:{color}; font-size:20px; font-weight:bold;'>{decision}</span>", unsafe_allow_html=True)

        monthly_repayment = loan_amount / max(term, 1)
        surplus = income * (1 - dti) - monthly_repayment
        st.info(f"**Estimated Monthly Surplus:** R {surplus:,.0f} | **Indicative Instalment:** R {monthly_repayment:,.0f}")

        if flags:
            st.warning("**Policy Override Flags:**\n- " + "\n- ".join(flags))

        # Factor Breakdown & Adverse Action Reasons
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

        # Top 3 Adverse Action Reasons
        top_risk = contrib[contrib > 0].sort_values(ascending=False).head(3)
        if len(top_risk) > 0:
            st.subheader("Top Adverse Action Reasons (NCA-style)")
            for feat, val in top_risk.items():
                st.write(f"- **{feat}** increased default risk (impact: +{val:.2f})")

        # What-If Simulator
        st.subheader("What-If Simulator")
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            new_dti = st.slider("Adjust DTI", 0.0, 1.0, float(dti), 0.01, key="wi_dti")
        with col_w2:
            new_util = st.slider("Adjust Utilization", 0.0, 1.0, float(utilization), 0.01, key="wi_util")
        whatif_data = dict(data)
        whatif_data["dti"] = new_dti
        whatif_data["utilization"] = new_util
        wi_score, wi_prob, _ = score_applicant(whatif_data)
        delta = wi_score - score
        st.metric("Simulated Score", wi_score, delta=f"{delta:+d} pts")

        # Score Distribution
        st.subheader("Score Distribution vs Training Population")
        fig2, ax2 = plt.subplots(figsize=(8, 3))
        ax2.hist(train_scores, bins=30, color="#1f77b4", alpha=0.7)
        ax2.axvline(score, color="red", linestyle="--", linewidth=2, label=f"Applicant: {score}")
        ax2.set_xlabel("Credit Score")
        ax2.set_ylabel("Count")
        ax2.legend()
        st.pyplot(fig2)

# =========================================================
# MODULE 2: Batch CSV Scoring
# =========================================================
elif menu == "Batch CSV Scoring":
    st.subheader("Upload Applicant CSV")
    st.caption("Required columns: age, income, loan_amount, term, emp_years, delinquencies, dti, utilization")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required = ["age", "income", "loan_amount", "term", "emp_years", "delinquencies", "dti", "utilization"]
        if all(c in batch_df.columns for c in required):
            results = []
            for _, row in batch_df.iterrows():
                d = row[required].to_dict()
                s, p, _ = score_applicant(d)
                dec, fl = policy_check(d, s)
                results.append({
                    **d, "Credit_Score": s, "Default_Prob": round(p, 4),
                    "Risk_Level": "Low" if p < 0.2 else ("Medium" if p < 0.5 else "High"),
                    "Decision": dec, "Flags": "; ".join(fl)
                })
            res_df = pd.DataFrame(results)
            st.dataframe(res_df)
            csv = res_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download Scored Results", csv, "scorelens_batch_results.csv", "text/csv")
        else:
            st.error("CSV missing required columns.")

# =========================================================
# MODULE 3: WoE / IV Feature Table
# =========================================================
elif menu == "WoE / IV Feature Table":
    st.subheader("Feature Information Value (IV) Summary")
    iv_df = pd.DataFrame({
        "Feature": list(iv_summary.keys()),
        "Information Value (IV)": [round(v, 4) for v in iv_summary.values()]
    }).sort_values("Information Value (IV)", ascending=False)

    def iv_strength(iv):
        if iv < 0.02: return "Unpredictive"
        elif iv < 0.1: return "Weak"
        elif iv < 0.3: return "Medium"
        elif iv < 0.5: return "Strong"
        else: return "Suspicious (Too High)"

    iv_df["Strength"] = iv_df["Information Value (IV)"].apply(iv_strength)
    st.dataframe(iv_df, use_container_width=True)
    st.caption("IV > 0.02 predictive; 0.1–0.3 medium; > 0.5 suspicious/leakage.")

# =========================================================
# MODULE 4: Threshold & Portfolio Simulator
# =========================================================
elif menu == "Threshold & Portfolio Simulator":
    st.subheader("Approval Cutoff Simulator")
    cutoff = st.slider("Minimum Score to Approve", 300, 850, 620, 5)

    # Score test set
    test_scores, test_probs = [], []
    for _, row in X_test.iterrows():
        s, p, _ = score_applicant(row.to_dict())
        test_scores.append(s)
        test_probs.append(p)
    test_scores = np.array(test_scores)
    test_probs = np.array(test_probs)

    approved_mask = test_scores >= cutoff
    approval_rate = approved_mask.mean()
    expected_default_rate = test_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Approval Rate", f"{approval_rate:.1%}")
    c2.metric("Approved Book Expected Default Rate", f"{expected_default_rate:.1%}")
    c3.metric("Applicants Approved", f"{approved_mask.sum()} / {len(test_scores)}")

    fig3, ax3 = plt.subplots(figsize=(8, 3))
    ax3.hist(test_scores, bins=30, color="#2ca02c", alpha=0.7)
    ax3.axvline(cutoff, color="red", linestyle="--", linewidth=2, label=f"Cutoff: {cutoff}")
    ax3.set_xlabel("Score")
    ax3.legend()
    st.pyplot(fig3)

# =========================================================
# MODULE 5: Model Monitoring (PSI)
# =========================================================
elif menu == "Model Monitoring (PSI)":
    st.subheader("Population Stability Index (PSI)")
    st.caption("Compares training score distribution vs simulated current/test distribution.")

    test_scores = []
    for _, row in X_test.iterrows():
        s, _, _ = score_applicant(row.to_dict())
        test_scores.append(s)
    test_scores = np.array(test_scores)

    bins = np.linspace(300, 850, 11)
    train_pct, _ = np.histogram(train_scores, bins=bins)
    test_pct, _ = np.histogram(test_scores, bins=bins)
    train_pct = np.maximum(train_pct / train_pct.sum(), 0.0001)
    test_pct = np.maximum(test_pct / test_pct.sum(), 0.0001)
    psi = np.sum((test_pct - train_pct) * np.log(test_pct / train_pct))

    if psi < 0.1:
        status, col = "STABLE (Green)", "green"
    elif psi < 0.25:
        status, col = "MONITOR (Amber)", "orange"
    else:
        status, col = "ALERT (Red)", "red"

    st.metric("PSI Value", f"{psi:.4f}")
    st.markdown(f"**Status:** <span style='color:{col}; font-weight:bold;'>{status}</span>", unsafe_allow_html=True)
    st.caption("PSI < 0.1 stable; 0.1–0.25 monitor; > 0.25 distribution shift alert.")

st.divider()
st.caption(f"ScoreLens | Test AUC: {auc:.2f} | Gini: {gini:.2f} | KS: {ks:.2f} | Synthetic SA-style data")
