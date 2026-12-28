import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | Credit Risk Decision Workbench",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 800; color: #0F172A; margin-bottom: 0.1rem; }
    .sub-title { font-size: 1.0rem; color: #475569; margin-bottom: 1.2rem; }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: left;
    }
    .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.8px; color: #64748B; font-weight: 600; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: #0F172A; margin-top: 0.2rem; }
    .badge-approve { background: #DCFCE7; color: #166534; padding: 6px 14px; border-radius: 20px; font-weight: 700; display: inline-block; }
    .badge-review  { background: #FEF3C7; color: #92400E; padding: 6px 14px; border-radius: 20px; font-weight: 700; display: inline-block; }
    .badge-decline { background: #FEE2E2; color: #991B1B; padding: 6px 14px; border-radius: 20px; font-weight: 700; display: inline-block; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. MODEL TRAINING & BINNING ENGINE (CACHED)
# ---------------------------------------------------------
@st.cache_resource
def train_scorecard():
    np.random.seed(42)
    n = 2400
    age = np.random.randint(18, 72, n)
    income = np.random.normal(24500, 11000, n).clip(3500, 130000)
    loan_amount = np.random.normal(115000, 48000, n).clip(10000, 550000)
    term = np.random.choice([12, 24, 36, 48, 60], n)
    emp_years = np.random.randint(0, 32, n)
    delinquencies = np.random.poisson(0.55, n)
    dti = np.random.uniform(0.05, 0.85, n)
    utilization = np.random.uniform(0.0, 1.0, n)

    logit = (
        -2.15
        + 1.15 * (dti - 0.40)
        + 1.35 * (utilization - 0.50)
        + 0.75 * delinquencies
        - 0.04 * (emp_years - 5)
        - 0.000015 * (income - 24500)
        + 0.000004 * (loan_amount - 115000)
        + np.random.normal(0, 0.42, n)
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

    df_eval = pd.DataFrame({"y": y_test.values, "p": y_prob}).sort_values("p", ascending=False)
    df_eval["cum_bad"] = (df_eval["y"] == 1).cumsum() / df_eval["y"].sum()
    df_eval["cum_good"] = (df_eval["y"] == 0).cumsum() / (df_eval["y"] == 0).sum()
    ks = (df_eval["cum_bad"] - df_eval["cum_good"]).abs().max()

    # Precompute training scores distribution
    train_scores = []
    for _, row in X_train_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        train_scores.append(max(300, min(850, s)))
    train_scores = np.array(train_scores)

    # Precompute test set scores & probs for fast simulation tabs
    test_scores, test_probs = [], []
    for _, row in X_test_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        test_scores.append(max(300, min(850, s)))
        test_probs.append(p)

    return (
        lr, binning_rules, auc, gini, ks,
        X_train_woe, iv_summary, train_scores,
        np.array(test_scores), np.array(test_probs)
    )


lr, binning_rules, auc, gini, ks, background_woe, iv_summary, train_scores, test_scores, test_probs = train_scorecard()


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


def policy_evaluate(d, score):
    flags = []
    if d["dti"] > 0.45:
        flags.append("NCA Affordability: Debt-to-Income ratio exceeds 45%")
    if d["delinquencies"] >= 2:
        flags.append("Repayment Conduct: 2 or more historical delinquencies")
    if d["utilization"] > 0.85:
        flags.append("Over-indebtedness: Revolving credit utilization >85%")
    if d["emp_years"] == 0 and d["income"] < 10000:
        flags.append("Income Stability: Unemployed or income below R10,000")

    if score >= 650 and not flags:
        decision = "APPROVE"
    elif score >= 580 and len(flags) <= 1:
        decision = "MANUAL REVIEW"
    else:
        decision = "DECLINE"
    return decision, flags


# ---------------------------------------------------------
# 3. HEADER & TOP EXECUTIVE METRICS
# ---------------------------------------------------------
st.markdown('<div class="main-title">⚡ ScoreLens</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Quantitative Credit Scorecard & Explainable Decision Engine (SA NCA-Aware)</div>', unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="kpi-card"><div class="kpi-label">Test ROC-AUC</div><div class="kpi-value">{auc:.3f}</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Gini Index</div><div class="kpi-value">{gini:.3f}</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="kpi-card"><div class="kpi-label">KS Statistic</div><div class="kpi-value">{ks:.3f}</div></div>', unsafe_allow_html=True)
k4.markdown('<div class="kpi-card"><div class="kpi-label">Score Range</div><div class="kpi-value">300 – 850</div></div>', unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------
# 4. WORKSPACE TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Applicant Assessment",
    "📂 Batch Portfolio Scorer",
    "📊 WoE & IV Feature Matrix",
    "🎛️ Cutoff & P&L Simulator",
    "📡 PSI Stability Monitor"
])

# =========================================================
# TAB 1: SINGLE APPLICANT ASSESSMENT
# =========================================================
with tab1:
    with st.form("credit_form"):
        st.subheader("Applicant Financial Profile")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age = st.number_input("Age", 18, 80, 32)
            emp_years = st.number_input("Employment Years", 0, 40, 4)
        with c2:
            income = st.number_input("Monthly Income (R)", 0, 300000, 18500, step=500)
            loan_amount = st.number_input("Loan Amount (R)", 0, 2000000, 120000, step=1000)
        with c3:
            term = st.number_input("Loan Term (months)", 6, 60, 36)
            delinquencies = st.number_input("Past Delinquencies", 0, 10, 0)
        with c4:
            dti = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, 0.01)
            utilization = st.slider("Credit Utilization", 0.0, 1.0, 0.60, 0.01)

        submitted = st.form_submit_button("Run Credit Assessment", use_container_width=True, type="primary")

    if submitted:
        data = {
            "age": age, "income": income, "loan_amount": loan_amount,
            "term": term, "emp_years": emp_years, "delinquencies": delinquencies,
            "dti": dti, "utilization": utilization
        }
        score, prob, input_woe = score_applicant(data)
        decision, flags = policy_evaluate(data, score)

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Credit Score", f"{score} / 850")
        r2.metric("Probability of Default", f"{prob:.1%}")
        r3.metric("Risk Tier", "Low Risk" if prob < 0.2 else ("Medium Risk" if prob < 0.5 else "High Risk"))
        badge_class = "badge-approve" if decision == "APPROVE" else ("badge-review" if decision == "MANUAL REVIEW" else "badge-decline")
        r4.markdown(f"**Policy Decision**<br><span class='{badge_class}'>{decision}</span>", unsafe_allow_html=True)

        # Affordability & Breakeven Analysis
        monthly_instalment = loan_amount / max(term, 1)
        monthly_surplus = income * (1 - dti) - monthly_instalment
        surplus_pct = monthly_surplus / max(income, 1)

        st.markdown("#### Affordability & Cashflow Check")
        a1, a2, a3 = st.columns(3)
        a1.metric("Indicative Monthly Instalment", f"R {monthly_instalment:,.0f}")
        a2.metric("Post-Debt Monthly Surplus", f"R {monthly_surplus:,.0f}")
        a3.metric("Surplus-to-Income Margin", f"{surplus_pct:.1%}")

        if flags:
            st.error("**Policy Override Warnings:**\n" + "\n".join([f"- {f}" for f in flags]))
        else:
            st.success("No NCA affordability or policy override flags triggered.")

        # Factor Breakdown + Score Curve
        st.divider()
        col_chart1, col_chart2 = st.columns([1.3, 1])
        with col_chart1:
            st.subheader("Explainable Risk Drivers (SHAP-Equivalent)")
            coefs = lr.coef_[0]
            x_val = input_woe.iloc[0].values
            x_mean = background_woe.mean().values
            shap_vals = coefs * (x_val - x_mean)
            contrib = pd.Series(shap_vals, index=input_woe.columns).sort_values()

            fig, ax = plt.subplots(figsize=(7, 3.8))
            colors = ["#DC2626" if v > 0 else "#16A34A" for v in contrib.values]
            ax.barh(contrib.index, contrib.values, color=colors)
            ax.axvline(0, color="#334155", linewidth=0.9)
            ax.set_xlabel("Impact on Default Log-Odds (+ Risk / - Safe)")
            st.pyplot(fig)

        with col_chart2:
            st.subheader("Population Percentile")
            fig2, ax2 = plt.subplots(figsize=(6, 3.8))
            ax2.hist(train_scores, bins=25, color="#3B82F6", alpha=0.65)
            ax2.axvline(score, color="#DC2626", linestyle="--", linewidth=2.2, label=f"Applicant ({score})")
            ax2.set_xlabel("Score")
            ax2.set_ylabel("Applicants")
            ax2.legend()
            st.pyplot(fig2)

        # Adverse Action Codes
        top_risk = contrib[contrib > 0].sort_values(ascending=False).head(3)
        if len(top_risk) > 0:
            st.subheader("Adverse Action Reason Codes (NCA Style)")
            for feat, val in top_risk.items():
                st.markdown(f"- **`{feat.upper()}_RISK`**: Increased default log-odds by `+{val:.2f}`.")

        # What-If Simulator
        st.divider()
        st.subheader("What-If Credit Restructuring Simulator")
        w1, w2 = st.columns(2)
        with w1:
            new_dti = st.slider("Simulate Lower DTI", 0.0, 1.0, float(dti), 0.01)
        with w2:
            new_util = st.slider("Simulate Lower Utilization", 0.0, 1.0, float(utilization), 0.01)
        whatif_data = dict(data)
        whatif_data["dti"] = new_dti
        whatif_data["utilization"] = new_util
        wi_score, wi_prob, _ = score_applicant(whatif_data)
        st.metric("Simulated Score", wi_score, delta=f"{wi_score - score:+d} pts vs current")

# =========================================================
# TAB 2: BATCH PORTFOLIO SCORER
# =========================================================
with tab2:
    st.subheader("Bulk Application Scoring")
    st.caption("Upload a CSV containing: age, income, loan_amount, term, emp_years, delinquencies, dti, utilization")

    # Provide sample CSV download
    sample_df = pd.DataFrame([{
        "age": 29, "income": 22000, "loan_amount": 90000, "term": 36,
        "emp_years": 3, "delinquencies": 0, "dti": 0.28, "utilization": 0.40
    }, {
        "age": 45, "income": 15000, "loan_amount": 180000, "term": 48,
        "emp_years": 1, "delinquencies": 2, "dti": 0.55, "utilization": 0.90
    }])
    st.download_button("Download Sample Input CSV", sample_df.to_csv(index=False).encode("utf-8"), "sample_applicants.csv", "text/csv")

    uploaded = st.file_uploader("Upload Applicant CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required = ["age", "income", "loan_amount", "term", "emp_years", "delinquencies", "dti", "utilization"]
        if all(c in batch_df.columns for c in required):
            rows = []
            for _, row in batch_df.iterrows():
                d = row[required].to_dict()
                s, p, _ = score_applicant(d)
                dec, fl = policy_evaluate(d, s)
                rows.append({
                    **d,
                    "Credit_Score": s,
                    "Default_Prob": round(p, 4),
                    "Risk_Tier": "Low" if p < 0.2 else ("Medium" if p < 0.5 else "High"),
                    "Decision": dec,
                    "Policy_Flags": "; ".join(fl)
                })
            res_df = pd.DataFrame(rows)
            st.dataframe(res_df, use_container_width=True)
            st.download_button(
                "Download Scored Portfolio CSV",
                res_df.to_csv(index=False).encode("utf-8"),
                "scorelens_portfolio_scored.csv",
                "text/csv"
            )
        else:
            st.error("Uploaded CSV is missing one or more required columns.")

# =========================================================
# TAB 3: WOE & IV FEATURE MATRIX
# =========================================================
with tab3:
    st.subheader("Weight of Evidence & Information Value Summary")
    iv_df = pd.DataFrame({
        "Feature": list(iv_summary.keys()),
        "Information Value (IV)": [round(v, 4) for v in iv_summary.values()]
    }).sort_values("Information Value (IV)", ascending=False)

    def iv_rating(iv):
        if iv < 0.02: return "Not Predictive"
        elif iv < 0.10: return "Weak"
        elif iv < 0.30: return "Medium"
        elif iv < 0.50: return "Strong"
        else: return "Very Strong / Check Leakage"

    iv_df["Predictive Strength"] = iv_df["Information Value (IV)"].apply(iv_rating)
    st.dataframe(iv_df, use_container_width=True, hide_index=True)
    st.caption("Standard credit scoring benchmark: IV > 0.02 predictive, 0.10–0.30 medium, > 0.30 strong.")

# =========================================================
# TAB 4: CUTOFF & PORTFOLIO P&L SIMULATOR
# =========================================================
with tab4:
    st.subheader("Approval Cutoff & Expected Default Exposure")
    cutoff = st.slider("Minimum Credit Score Cutoff", 300, 850, 620, 5)
    approved_mask = test_scores >= cutoff
    approval_rate = approved_mask.mean()
    exp_default_rate = test_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0
    bad_rate_captured = 1 - (test_probs[approved_mask].sum() / max(test_probs.sum(), 1e-6))

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Approval Rate", f"{approval_rate:.1%}")
    s2.metric("Approved Book Default Rate", f"{exp_default_rate:.1%}")
    s3.metric("Bad Debt Avoided", f"{bad_rate_captured:.1%}")
    s4.metric("Approved Count", f"{approved_mask.sum()} / {len(test_scores)}")

    fig3, ax3 = plt.subplots(figsize=(8, 3))
    ax3.hist(test_scores, bins=30, color="#0EA5E9", alpha=0.7)
    ax3.axvline(cutoff, color="#DC2626", linestyle="--", linewidth=2, label=f"Cutoff: {cutoff}")
    ax3.set_xlabel("Credit Score")
    ax3.set_ylabel("Test Applicants")
    ax3.legend()
    st.pyplot(fig3)

# =========================================================
# TAB 5: PSI STABILITY MONITOR
# =========================================================
with tab5:
    st.subheader("Population Stability Index (PSI) Monitor")
    bins = np.linspace(300, 850, 11)
    train_pct, _ = np.histogram(train_scores, bins=bins)
    test_pct, _ = np.histogram(test_scores, bins=bins)
    train_pct = np.maximum(train_pct / train_pct.sum(), 0.0001)
    test_pct = np.maximum(test_pct / test_pct.sum(), 0.0001)
    psi = np.sum((test_pct - train_pct) * np.log(test_pct / train_pct))

    if psi < 0.1:
        status_text = "🟢 STABLE (No distribution shift)"
    elif psi < 0.25:
        status_text = "🟠 MONITOR (Moderate shift)"
    else:
        status_text = "🔴 ALERT (Significant shift)"

    st.metric("PSI Value", f"{psi:.4f}")
    st.subheader(status_text)
    st.caption("PSI < 0.10: Stable | 0.10 – 0.25: Monitor | > 0.25: Recalibrate model")

st.divider()
st.caption("ScoreLens Workbench · Built for South African retail credit analytics · Synthetic SA-style data")
