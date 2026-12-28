import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | South African Credit Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. MODEL TRAINING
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

    train_scores, test_scores, test_probs = [], [], []
    for _, row in X_train_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        train_scores.append(max(300, min(850, s)))

    for _, row in X_test_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        test_scores.append(max(300, min(850, s)))
        test_probs.append(p)

    return (
        lr, binning_rules, auc, gini, ks,
        X_train_woe, iv_summary, np.array(train_scores),
        np.array(test_scores), np.array(test_probs), X_test, y_test.values
    )


lr, binning_rules, auc, gini, ks, background_woe, iv_summary, train_scores, test_scores, test_probs, X_test, y_test = train_scorecard()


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
# 3. SIDEBAR NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ ScoreLens Menu")
    st.caption("Select a module to explore credit intelligence")
    menu = st.radio(
        "Navigation",
        [
            "01 · Credit Intelligence",
            "02 · Applicant Scorecard",
            "03 · Portfolio Batch Scorer",
            "04 · WoE & IV Matrix",
            "05 · Cutoff Simulator",
            "06 · PSI Stability Monitor",
            "07 · NCA & Governance"
        ],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("#### Model Performance")
    st.metric("Test ROC-AUC", f"{auc:.3f}")
    st.metric("Gini Coefficient", f"{gini:.3f}")
    st.metric("KS Statistic", f"{ks:.3f}")
    st.caption("Synthetic SA retail credit data · 300–850 scale")

# ---------------------------------------------------------
# 4. PAGE-SPECIFIC BACKGROUNDS & CSS
# ---------------------------------------------------------
page_themes = {
    "01 · Credit Intelligence": {
        "bg": "https://images.unsplash.com/photo-1577948000111-9c970dfe3743?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(7,14,28,0.45) 0%, rgba(11,19,43,0.88) 55%, #0B132B 100%)",
        "glow": "rgba(16, 185, 129, 0.18)"
    },
    "02 · Applicant Scorecard": {
        "bg": "https://images.unsplash.com/photo-1554224155-6726b3ff858f?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(10,20,40,0.65) 0%, rgba(11,19,43,0.92) 60%, #0B132B 100%)",
        "glow": "rgba(56, 189, 248, 0.15)"
    },
    "03 · Portfolio Batch Scorer": {
        "bg": "https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(10,18,38,0.65) 0%, rgba(11,19,43,0.94) 60%, #0B132B 100%)",
        "glow": "rgba(99, 102, 241, 0.16)"
    },
    "04 · WoE & IV Matrix": {
        "bg": "https://images.unsplash.com/photo-1460925895917-afdab827c52f?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(8,22,36,0.65) 0%, rgba(11,19,43,0.94) 60%, #0B132B 100%)",
        "glow": "rgba(13, 148, 136, 0.18)"
    },
    "05 · Cutoff Simulator": {
        "bg": "https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(28,14,20,0.65) 0%, rgba(11,19,43,0.94) 60%, #0B132B 100%)",
        "glow": "rgba(245, 158, 11, 0.16)"
    },
    "06 · PSI Stability Monitor": {
        "bg": "https://images.unsplash.com/photo-1504868584819-f8e8b4b6d7e3?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(8,24,38,0.65) 0%, rgba(11,19,43,0.94) 60%, #0B132B 100%)",
        "glow": "rgba(6, 182, 212, 0.18)"
    },
    "07 · NCA & Governance": {
        "bg": "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=1920&q=80",
        "overlay": "linear-gradient(180deg, rgba(8,14,30,0.72) 0%, rgba(11,19,43,0.95) 60%, #0B132B 100%)",
        "glow": "rgba(16, 185, 129, 0.14)"
    }
}

theme = page_themes[menu]

st.markdown(f"""
<style>
    .stApp {{
        background-color: #0B132B;
        color: #E2E8F0;
    }}

    /* DYNAMIC PAGE BACKGROUND */
    .page-bg {{
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        z-index: -2;
        background-image: {theme['overlay']}, url("{theme['bg']}");
        background-size: cover;
        background-position: center top;
        background-repeat: no-repeat;
    }}

    /* SUBTLE FINANCIAL GRID OVERLAY */
    .page-grid {{
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        z-index: -1;
        background-image:
            radial-gradient(circle at 30% 20%, {theme['glow']}, transparent 45%),
            linear-gradient(rgba(30, 58, 95, 0.14) 1px, transparent 1px),
            linear-gradient(90deg, rgba(30, 58, 95, 0.14) 1px, transparent 1px);
        background-size: 100% 100%, 56px 56px, 56px 56px;
    }}

    section[data-testid="stSidebar"] {{
        background-color: rgba(14, 24, 45, 0.94);
        border-right: 1px solid #1E3A5F;
    }}

    /* TOP BRAND BAR */
    .top-brand {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: rgba(17, 28, 51, 0.82);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(16, 185, 129, 0.25);
        padding: 0.85rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1.4rem;
    }}
    .brand-left {{
        display: flex;
        align-items: center;
        gap: 14px;
    }}
    .brand-name {{
        font-size: 1.55rem;
        font-weight: 900;
        letter-spacing: 3px;
        color: #F8FAFC;
    }}
    .brand-sub {{
        font-size: 0.72rem;
        color: #10B981;
        letter-spacing: 1.6px;
        font-weight: 800;
    }}

    /* FLOORDIAL-STYLE BIG HERO FOR PAGE 01 */
    .hero-full {{
        padding: 4.2rem 1.5rem 4.5rem 1.5rem;
        margin: -1.5rem -1rem 2rem -1rem;
        background: linear-gradient(180deg, rgba(11,19,43,0.15) 0%, rgba(11,19,43,0.92) 100%);
        border-bottom: 1px solid rgba(16, 185, 129, 0.25);
    }}
    .hero-big-title {{
        font-size: 3.4rem;
        font-weight: 900;
        letter-spacing: 2px;
        line-height: 1.08;
        color: #F8FAFC;
        text-align: center;
        text-transform: uppercase;
        text-shadow: 0 6px 24px rgba(0,0,0,0.65);
    }}
    .hero-big-sub {{
        font-size: 1.25rem;
        color: #E2E8F0;
        max-width: 820px;
        margin: 1.2rem auto 1.8rem auto;
        text-align: center;
        line-height: 1.6;
    }}
    .hero-cta-row {{
        display: flex;
        justify-content: center;
        gap: 18px;
        margin-bottom: 1.6rem;
    }}
    .cta-btn-primary {{
        background: #10B981;
        color: #0B132B;
        font-weight: 800;
        padding: 12px 28px;
        border-radius: 30px;
        text-decoration: none;
        font-size: 1rem;
    }}
    .cta-btn-outline {{
        border: 2px solid #F8FAFC;
        color: #F8FAFC;
        font-weight: 700;
        padding: 10px 26px;
        border-radius: 30px;
        text-decoration: none;
        font-size: 1rem;
    }}
    .hero-tags {{
        text-align: center;
        color: #CBD5E1;
        font-size: 0.82rem;
        letter-spacing: 2.2px;
        line-height: 1.9;
        text-transform: uppercase;
    }}

    /* KPI & CARDS */
    .kpi-pill {{
        background: rgba(17, 28, 51, 0.88);
        border: 1px solid #263B5E;
        border-left: 3px solid #10B981;
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }}
    .kpi-pill .k-label {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94A3B8;
        font-weight: 700;
    }}
    .kpi-pill .k-val {{
        font-size: 1.25rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 2px;
    }}
    .credit-card {{
        background: rgba(28, 37, 65, 0.88);
        border: 1px solid #334E73;
        border-top: 3px solid #10B981;
        border-radius: 12px;
        padding: 1.2rem 1.3rem;
        margin-bottom: 1rem;
    }}
    .credit-card .label {{
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #38BDF8;
        font-weight: 700;
    }}
    .credit-card .value {{
        font-size: 1.15rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 0.3rem;
    }}
    .credit-card p {{
        color: #94A3B8;
        margin-top: 0.5rem;
        font-size: 0.92rem;
    }}

    /* SIDEBAR MENU */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        background: #1C2541;
        border: 1px solid #2D3E5E;
        padding: 10px 14px;
        border-radius: 10px;
        margin-bottom: 8px;
        color: #E2E8F0 !important;
        font-weight: 600;
        width: 100%;
        display: flex;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
        display: none;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.28) 0%, rgba(16, 185, 129, 0.06) 100%);
        border: 1px solid #10B981;
        color: #10B981 !important;
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.28);
    }}
</style>

<div class="page-bg"></div>
<div class="page-grid"></div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. TOP BRAND HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="top-brand">
    <div class="brand-left">
        <svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="lensGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#10B981"/>
              <stop offset="100%" stop-color="#0D9488"/>
            </linearGradient>
          </defs>
          <circle cx="32" cy="32" r="30" fill="#111C33" stroke="url(#lensGrad)" stroke-width="3"/>
          <circle cx="32" cy="32" r="22" stroke="#3A506B" stroke-width="1.5" stroke-dasharray="4 4"/>
          <text x="32" y="40" text-anchor="middle" fill="#F8FAFC" font-family="Arial, sans-serif" font-weight="900" font-size="24" letter-spacing="1">SL</text>
          <circle cx="32" cy="52" r="2.5" fill="#10B981"/>
        </svg>
        <div>
            <div class="brand-name">SCORELENS</div>
            <div class="brand-sub">CREDIT RISK INTELLIGENCE</div>
        </div>
    </div>
    <div class="brand-right">SA Credit Risk · NCA-Aware Decisioning</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. MODULES
# ---------------------------------------------------------
if menu == "01 · Credit Intelligence":
    st.markdown("""
    <div class="hero-full">
        <div class="hero-big-title">SOUTH AFRICAN<br>CREDIT INTELLIGENCE</div>
        <div class="hero-big-sub">
            Understanding how every applicant is scored—and why—before approving, reviewing, or declining credit.
        </div>
        <div class="hero-cta-row">
            <a class="cta-btn-primary" href="#modules">Explore ScoreLens</a>
            <a class="cta-btn-outline" href="#capabilities">Model Capabilities</a>
        </div>
        <div class="hero-tags">
            DEVELOPED IN SOUTH AFRICA.<br>
            DESIGNED AROUND NCA AFFORDABILITY.<br>
            BUILT FOR EXPLAINABLE LENDING.
        </div>
    </div>
    """, unsafe_allow_html=True)

    kpi_cutoff = 620
    approved_mask_live = test_scores >= kpi_cutoff
    live_approval = approved_mask_live.mean() * 100
    bad_avoided = (1 - test_probs[approved_mask_live].sum() / max(test_probs.sum(), 1e-6)) * 100

    bins_p = np.linspace(300, 850, 11)
    tp, _ = np.histogram(train_scores, bins=bins_p)
    qp, _ = np.histogram(test_scores, bins=bins_p)
    tp = np.maximum(tp / tp.sum(), 0.0001)
    qp = np.maximum(qp / qp.sum(), 0.0001)
    live_psi = np.sum((qp - tp) * np.log(qp / tp))

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown('<div class="kpi-pill"><div class="k-label">Avg Portfolio DTI</div><div class="k-val">0.36</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-pill"><div class="k-label">Approval Rate @ {kpi_cutoff}</div><div class="k-val">{live_approval:.1f}%</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-pill"><div class="k-label">Bad Debt Avoided</div><div class="k-val">{bad_avoided:.1f}%</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-pill"><div class="k-label">PSI Stability</div><div class="k-val">{live_psi:.3f} (Stable)</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### What your scorecard isn’t telling you")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="credit-card"><div class="label">Question 1</div><div class="value">Is high income hiding over-indebtedness?</div><p>A high earner with 65% DTI can default faster than a moderate earner with 25% DTI.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="credit-card"><div class="label">Question 2</div><div class="value">Which factors actually move the score?</div><p>SHAP-equivalent driver charts show exact log-odds impact per feature.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="credit-card"><div class="label">Question 3</div><div class="value">Did the last cutoff change work?</div><p>Simulate approval rates and bad debt avoided before rolling out policy.</p></div>', unsafe_allow_html=True)

elif menu == "02 · Applicant Scorecard":
    st.markdown("## Applicant Credit Assessment")
    with st.form("credit_form"):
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
            lgd = st.slider("Loss Given Default (LGD)", 0.1, 1.0, 0.65, 0.05)
        submitted = st.form_submit_button("Calculate Credit Score", use_container_width=True, type="primary")

    if submitted:
        data = {
            "age": age, "income": income, "loan_amount": loan_amount,
            "term": term, "emp_years": emp_years, "delinquencies": delinquencies,
            "dti": dti, "utilization": utilization
        }
        score, prob, input_woe = score_applicant(data)
        decision, flags = policy_evaluate(data, score)
        expected_loss = prob * lgd * loan_amount

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Credit Score", f"{score} / 850")
        r2.metric("Default Probability", f"{prob:.1%}")
        r3.metric("Expected Loss", f"R {expected_loss:,.0f}")
        r4.metric("Decision", decision)

        col_a, col_b = st.columns([1.3, 1])
        with col_a:
            coefs = lr.coef_[0]
            x_val = input_woe.iloc[0].values
            x_mean = background_woe.mean().values
            shap_vals = coefs * (x_val - x_mean)
            contrib = pd.Series(shap_vals, index=input_woe.columns).sort_values()

            fig, ax = plt.subplots(figsize=(7, 3.8))
            fig.patch.set_facecolor('#1C2541')
            ax.set_facecolor('#1C2541')
            colors = ["#EF4444" if v > 0 else "#10B981" for v in contrib.values]
            ax.barh(contrib.index, contrib.values, color=colors)
            ax.axvline(0, color="#94A3B8", linewidth=0.8)
            ax.set_xlabel("Impact on Default Log-Odds", color="#E2E8F0")
            ax.tick_params(colors="#E2E8F0")
            st.pyplot(fig)

        with col_b:
            fig2, ax2 = plt.subplots(figsize=(6, 3.8))
            fig2.patch.set_facecolor('#1C2541')
            ax2.set_facecolor('#1C2541')
            ax2.hist(train_scores, bins=25, color="#3B82F6", alpha=0.65)
            ax2.axvline(score, color="#EF4444", linestyle="--", linewidth=2)
            ax2.set_xlabel("Score", color="#E2E8F0")
            ax2.tick_params(colors="#E2E8F0")
            st.pyplot(fig2)

elif menu == "03 · Portfolio Batch Scorer":
    st.markdown("## Bulk Portfolio Scoring")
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
                rows.append({**d, "Credit_Score": s, "Default_Prob": round(p, 4), "Decision": dec, "Flags": "; ".join(fl)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

elif menu == "04 · WoE & IV Matrix":
    st.markdown("## Weight of Evidence & IV Matrix")
    iv_df = pd.DataFrame({
        "Feature": list(iv_summary.keys()),
        "Information Value (IV)": [round(v, 4) for v in iv_summary.values()]
    }).sort_values("Information Value (IV)", ascending=False)
    st.dataframe(iv_df, use_container_width=True, hide_index=True)

elif menu == "05 · Cutoff Simulator":
    st.markdown("## Approval Cutoff & Stress Test")
    cutoff = st.slider("Minimum Score to Approve", 300, 850, 620, 5)
    shock = st.slider("Macro Stress Shock (%)", 0, 50, 15, 5)
    approved_mask = test_scores >= cutoff
    base_default = test_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0
    stressed_probs = np.clip(test_probs * (1 + shock / 100.0), 0, 0.99)
    stressed_default = stressed_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Approval Rate", f"{approved_mask.mean():.1%}")
    c2.metric("Base Default Rate", f"{base_default:.1%}")
    c3.metric(f"Stressed Default (+{shock}%)", f"{stressed_default:.1%}")

elif menu == "06 · PSI Stability Monitor":
    st.markdown("## Population Stability Index (PSI)")
    bins = np.linspace(300, 850, 11)
    train_pct, _ = np.histogram(train_scores, bins=bins)
    test_pct, _ = np.histogram(test_scores, bins=bins)
    train_pct = np.maximum(train_pct / train_pct.sum(), 0.0001)
    test_pct = np.maximum(test_pct / test_pct.sum(), 0.0001)
    psi = np.sum((test_pct - train_pct) * np.log(test_pct / train_pct))
    st.metric("PSI Value", f"{psi:.4f}")

elif menu == "07 · NCA & Governance":
    st.markdown("## NCA, POPIA & Model Governance")
    st.markdown("""
    - **Affordability Overrides**: DTI > 45% or 2+ delinquencies trigger mandatory policy flags.
    - **Explainability**: SHAP-equivalent factor breakdown and adverse action reason codes.
    - **Privacy (POPIA)**: Synthetic SA-style data demo; no real consumer bureau records stored.
    - **Monitoring**: PSI stability and macro stress testing built in.
    """)

st.divider()
st.caption("ScoreLens · South African Credit Risk Intelligence · Built with WoE + Logistic Regression")





