import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | Credit Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. ANIMATED BACKGROUND + SPLASH + THEME CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    /* ANIMATED QUANT BACKGROUND */
    .bg-grid {
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        z-index: -2;
        background-color: #0B132B;
        background-image:
            radial-gradient(circle at 20% 20%, rgba(16, 185, 129, 0.12), transparent 35%),
            radial-gradient(circle at 80% 70%, rgba(56, 189, 248, 0.10), transparent 40%),
            linear-gradient(rgba(30, 58, 95, 0.22) 1px, transparent 1px),
            linear-gradient(90deg, rgba(30, 58, 95, 0.22) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 48px 48px, 48px 48px;
        animation: bgShift 18s ease-in-out infinite alternate;
    }
    @keyframes bgShift {
        0%   { background-position: 0 0, 0 0, 0 0, 0 0; }
        100% { background-position: 0 0, 0 0, 24px 24px, 24px 24px; }
    }

    .stApp {
        background: transparent;
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] {
        background-color: #0E182D;
        border-right: 1px solid #1E3A5F;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #10B981;
    }

    /* SPLASH SCREEN */
    .splash-overlay {
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        background: radial-gradient(circle at center, #13203d 0%, #0B132B 70%, #060B18 100%);
        z-index: 999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        animation: splashFadeOut 0.9s ease-in-out 2.2s forwards;
        pointer-events: none;
    }
    .splash-logo-ring {
        animation: pulseGlow 1.8s infinite ease-in-out;
        filter: drop-shadow(0 0 22px rgba(16, 185, 129, 0.65));
    }
    .splash-title {
        font-size: 2.6rem;
        font-weight: 900;
        letter-spacing: 6px;
        color: #F8FAFC;
        margin-top: 18px;
    }
    .splash-sub {
        font-size: 0.95rem;
        letter-spacing: 3px;
        color: #10B981;
        font-weight: 700;
        margin-top: 6px;
    }
    .splash-bar {
        width: 200px;
        height: 4px;
        background: #1E3A5F;
        border-radius: 4px;
        margin-top: 24px;
        overflow: hidden;
    }
    .splash-bar-fill {
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, #10B981, #38BDF8);
        transform-origin: left;
        animation: loadBar 2.1s linear forwards;
    }
    @keyframes splashFadeOut {
        0%   { opacity: 1; visibility: visible; }
        100% { opacity: 0; visibility: hidden; }
    }
    @keyframes pulseGlow {
        0%, 100% { transform: scale(1); }
        50%      { transform: scale(1.08); }
    }
    @keyframes loadBar {
        from { transform: scaleX(0); }
        to   { transform: scaleX(1); }
    }

    /* TOP BRAND HEADER */
    .top-brand {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(90deg, #111C33 0%, #162544 100%);
        border: 1px solid #1E3A5F;
        border-bottom: 3px solid #10B981;
        padding: 1rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.6rem;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .brand-name {
        font-size: 1.65rem;
        font-weight: 900;
        letter-spacing: 3px;
        color: #F8FAFC;
        line-height: 1.05;
    }
    .brand-sub {
        font-size: 0.75rem;
        color: #10B981;
        letter-spacing: 1.8px;
        font-weight: 800;
        margin-top: 4px;
    }
    .brand-right {
        font-size: 0.88rem;
        color: #94A3B8;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 6px 14px;
        border-radius: 20px;
    }

    /* HERO */
    .hero-box {
        background: linear-gradient(135deg, rgba(22,37,68,0.92) 0%, rgba(17,28,51,0.92) 100%);
        border: 1px solid #2B4268;
        border-left: 5px solid #10B981;
        border-radius: 14px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.6rem;
        backdrop-filter: blur(8px);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 900;
        color: #F8FAFC;
        margin: 0 0 0.5rem 0;
    }
    .hero-text {
        font-size: 1.05rem;
        color: #CBD5E1;
        max-width: 850px;
        line-height: 1.6;
    }

    /* KPI PILLS */
    .kpi-pill {
        background: rgba(17, 28, 51, 0.9);
        border: 1px solid #263B5E;
        border-left: 3px solid #10B981;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        backdrop-filter: blur(6px);
    }
    .kpi-pill .k-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94A3B8;
        font-weight: 700;
    }
    .kpi-pill .k-val {
        font-size: 1.3rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 2px;
    }

    /* FEATURE CARDS */
    .credit-card {
        background: rgba(28, 37, 65, 0.92);
        border: 1px solid #334E73;
        border-top: 3px solid #10B981;
        border-radius: 12px;
        padding: 1.2rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(0,0,0,0.25);
        transition: transform 0.2s ease;
    }
    .credit-card:hover {
        transform: translateY(-3px);
        border-color: #10B981;
    }
    .credit-card .label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #38BDF8;
        font-weight: 700;
    }
    .credit-card .value {
        font-size: 1.15rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 0.3rem;
    }
    .credit-card p {
        color: #94A3B8;
        margin-top: 0.5rem;
        font-size: 0.92rem;
    }

    /* CAPABILITY TILES */
    .cap-tile {
        background: rgba(17, 28, 51, 0.9);
        border: 1px solid #263B5E;
        border-radius: 12px;
        padding: 1.1rem;
        text-align: center;
    }
    .cap-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1.1px;
        color: #94A3B8;
        font-weight: 600;
    }
    .cap-val {
        font-size: 1.35rem;
        font-weight: 800;
        color: #10B981;
        margin-top: 0.3rem;
    }

    /* BADGES */
    .badge-approve {
        background: rgba(16, 185, 129, 0.18);
        color: #10B981;
        border: 1px solid #10B981;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 800;
        display: inline-block;
    }
    .badge-review {
        background: rgba(245, 158, 11, 0.18);
        color: #F59E0B;
        border: 1px solid #F59E0B;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 800;
        display: inline-block;
    }
    .badge-decline {
        background: rgba(239, 68, 68, 0.18);
        color: #EF4444;
        border: 1px solid #EF4444;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 800;
        display: inline-block;
    }

    /* SIDEBAR MENU */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: #1C2541;
        border: 1px solid #2D3E5E;
        padding: 10px 14px;
        border-radius: 10px;
        margin-bottom: 8px;
        color: #E2E8F0 !important;
        font-weight: 600;
        transition: all 0.2s ease;
        width: 100%;
        display: flex;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        border-color: #10B981;
        background: #23304F;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.28) 0%, rgba(16, 185, 129, 0.06) 100%);
        border: 1px solid #10B981;
        color: #10B981 !important;
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.28);
    }
</style>

<!-- Animated Background Div -->
<div class="bg-grid"></div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. SPLASH OVERLAY
# ---------------------------------------------------------
st.markdown("""
<div class="splash-overlay">
    <div class="splash-logo-ring">
        <svg width="128" height="128" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="lensGradSplash" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#10B981"/>
              <stop offset="100%" stop-color="#0D9488"/>
            </linearGradient>
          </defs>
          <circle cx="32" cy="32" r="30" fill="#111C33" stroke="url(#lensGradSplash)" stroke-width="3"/>
          <circle cx="32" cy="32" r="22" stroke="#3A506B" stroke-width="1.5" stroke-dasharray="4 4"/>
          <text x="32" y="40" text-anchor="middle" fill="#F8FAFC" font-family="Arial, sans-serif" font-weight="900" font-size="24" letter-spacing="1">SL</text>
          <circle cx="32" cy="52" r="2.5" fill="#10B981"/>
        </svg>
    </div>
    <div class="splash-title">SCORELENS</div>
    <div class="splash-sub">SA CREDIT DECISION ENGINE</div>
    <div style="margin-top:16px; color:#94A3B8; font-size:0.82rem;">
        ✓ WoE Binning Engine &nbsp;·&nbsp; ✓ NCA Affordability &nbsp;·&nbsp; ✓ SHAP Factor Breakdown
    </div>
    <div class="splash-bar"><div class="splash-bar-fill"></div></div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 4. MODEL TRAINING & ENGINE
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


def draw_score_gauge(score):
    fig, ax = plt.subplots(figsize=(5, 2.8), subplot_kw={'projection': 'polar'})
    fig.patch.set_facecolor('#0B132B')
    ax.set_facecolor('#0B132B')
    norm_score = max(0.0, min(1.0, (score - 300) / 550.0))

    ax.bar(np.linspace(0, np.pi * (1 - 0.507), 30), 0.18, width=0.12, color='#EF4444', alpha=0.85, bottom=0.62)
    ax.bar(np.linspace(np.pi * (1 - 0.635), np.pi * (1 - 0.507), 12), 0.18, width=0.12, color='#F59E0B', alpha=0.85, bottom=0.62)
    ax.bar(np.linspace(0, np.pi * (1 - 0.635), 30), 0.18, width=0.12, color='#10B981', alpha=0.85, bottom=0.62)

    needle_angle = np.pi * (1 - norm_score)
    ax.annotate('', xy=(needle_angle, 0.78), xytext=(needle_angle, 0.1),
                arrowprops=dict(facecolor='#F8FAFC', width=3, headwidth=9))

    ax.set_ylim(0, 1.15)
    ax.set_theta_zero_location('W')
    ax.set_theta_direction(-1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['polar'].set_visible(False)
    st.pyplot(fig)


# ---------------------------------------------------------
# 5. HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="top-brand">
    <div class="brand-left">
        <svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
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
# 6. SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ ScoreLens Menu")
    menu = st.radio(
        "Navigation",
        [
            "01 · Credit Intelligence",
            "02 · Applicant Scorecard",
            "03 · Portfolio Batch Scorer",
            "04 · WoE & IV Matrix",
            "05 · Cutoff & Stress Test",
            "06 · PSI Stability Monitor",
            "07 · Cohorts & Risk Bands",
            "08 · Model Card & Governance"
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
# 7. MODULES
# ---------------------------------------------------------
if menu == "01 · Credit Intelligence":
    st.markdown("""
    <div class="hero-box">
        <div class="hero-title">South African Credit Intelligence</div>
        <div class="hero-text">
            ScoreLens helps lenders understand how every applicant is scored—and <b>why</b>—before approving,
            reviewing, or declining credit. Every decision is transparent, auditable, and aligned with
            NCA affordability principles.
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
    k4.markdown(f'<div class="kpi-pill"><div class="k-label">PSI Stability</div><div class="k-val">{live_psi:.3f}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### What your scorecard isn’t telling you")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="credit-card"><div class="label">Question 1</div><div class="value">Is high income hiding over-indebtedness?</div><p>A high earner with 65% DTI can default faster than a moderate earner with 25% DTI.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="credit-card"><div class="label">Question 2</div><div class="value">Which factors actually move the score?</div><p>SHAP-equivalent driver charts show exact log-odds impact per feature.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="credit-card"><div class="label">Question 3</div><div class="value">Did the last cutoff change work?</div><p>Simulate approval rates and bad debt avoided before rolling out policy.</p></div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### Core Capabilities")
    f1, f2, f3, f4 = st.columns(4)
    f1.markdown('<div class="cap-tile"><div class="cap-label">Explainability</div><div class="cap-val">Linear SHAP</div></div>', unsafe_allow_html=True)
    f2.markdown('<div class="cap-tile"><div class="cap-label">Compliance</div><div class="cap-val">NCA / POPIA</div></div>', unsafe_allow_html=True)
    f3.markdown('<div class="cap-tile"><div class="cap-label">Expected Loss</div><div class="cap-val">PD × LGD × EAD</div></div>', unsafe_allow_html=True)
    f4.markdown('<div class="cap-tile"><div class="cap-label">Monitoring</div><div class="cap-val">PSI + Stress Test</div></div>', unsafe_allow_html=True)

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

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Credit Score", f"{score} / 850")
        r2.metric("Default Probability", f"{prob:.1%}")
        r3.metric("Expected Loss (R)", f"R {expected_loss:,.0f}")
        badge_class = "badge-approve" if decision == "APPROVE" else ("badge-review" if decision == "MANUAL REVIEW" else "badge-decline")
        r4.markdown(f"**Decision**<br><span class='{badge_class}'>{decision}</span>", unsafe_allow_html=True)

        g1, g2 = st.columns([1, 1.4])
        with g1:
            st.markdown("#### Credit Score Dial")
            draw_score_gauge(score)
        with g2:
            monthly_instalment = loan_amount / max(term, 1)
            monthly_surplus = income * (1 - dti) - monthly_instalment
            st.markdown("#### Affordability & Expected Loss")
            st.info(f"**Monthly Instalment:** R {monthly_instalment:,.0f} | **Monthly Surplus:** R {monthly_surplus:,.0f}")
            st.info(f"**Expected Credit Loss (EL = PD × LGD × EAD):** R {expected_loss:,.0f}")
            if flags:
                st.warning("**NCA Policy Flags:**\n" + "\n".join([f"- {f}" for f in flags]))

        st.divider()
        col_a, col_b = st.columns([1.3, 1])
        with col_a:
            st.subheader("Explainable Factor Breakdown")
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
            st.subheader("Population Distribution")
            fig2, ax2 = plt.subplots(figsize=(6, 3.8))
            fig2.patch.set_facecolor('#1C2541')
            ax2.set_facecolor('#1C2541')
            ax2.hist(train_scores, bins=25, color="#3B82F6", alpha=0.65)
            ax2.axvline(score, color="#EF4444", linestyle="--", linewidth=2, label=f"Applicant: {score}")
            ax2.set_xlabel("Score", color="#E2E8F0")
            ax2.set_ylabel("Count", color="#E2E8F0")
            ax2.tick_params(colors="#E2E8F0")
            ax2.legend()
            st.pyplot(fig2)

        top_risk = contrib[contrib > 0].sort_values(ascending=False).head(3)
        if len(top_risk) > 0:
            st.subheader("Adverse Action Reasons (NCA Style)")
            for feat, val in top_risk.items():
                st.markdown(f"- **`{feat.upper()}_RISK`**: Increased default log-odds by `+{val:.2f}`.")

        report_text = f"""SCORELENS CREDIT ASSESSMENT REPORT
==================================
Score: {score} / 850
PD: {prob:.1%}
Expected Loss: R {expected_loss:,.0f}
Decision: {decision}
Flags: {', '.join(flags) if flags else 'None'}
"""
        st.download_button("📄 Download Credit Assessment Report", report_text, "scorelens_report.txt", "text/plain")

elif menu == "03 · Portfolio Batch Scorer":
    st.markdown("## Bulk Portfolio Scoring")
    sample_df = pd.DataFrame([{
        "age": 29, "income": 22000, "loan_amount": 90000, "term": 36,
        "emp_years": 3, "delinquencies": 0, "dti": 0.28, "utilization": 0.40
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
                rows.append({**d, "Credit_Score": s, "Default_Prob": round(p, 4), "Decision": dec, "Flags": "; ".join(fl)})
            res_df = pd.DataFrame(rows)
            st.dataframe(res_df, use_container_width=True)
            st.download_button("Download Scored CSV", res_df.to_csv(index=False).encode("utf-8"), "scorelens_results.csv", "text/csv")

elif menu == "04 · WoE & IV Matrix":
    st.markdown("## Weight of Evidence & Information Value Matrix")
    iv_df = pd.DataFrame({
        "Feature": list(iv_summary.keys()),
        "Information Value (IV)": [round(v, 4) for v in iv_summary.values()]
    }).sort_values("Information Value (IV)", ascending=False)
    def iv_rating(iv):
        if iv < 0.02: return "Unpredictive"
        elif iv < 0.10: return "Weak"
        elif iv < 0.30: return "Medium"
        elif iv < 0.50: return "Strong"
        else: return "Suspicious"
    iv_df["Strength"] = iv_df["Information Value (IV)"].apply(iv_rating)
    st.dataframe(iv_df, use_container_width=True, hide_index=True)

elif menu == "05 · Cutoff & Stress Test":
    st.markdown("## Approval Cutoff & Macro Stress Simulator")
    cutoff = st.slider("Minimum Score to Approve", 300, 850, 620, 5)
    shock = st.slider("Macro Stress Shock: DTI / Rate Increase (%)", 0, 50, 15, 5)

    # Base approval
    approved_mask = test_scores >= cutoff
    base_default = test_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0

    # Stressed probabilities (elevated default)
    stressed_probs = np.clip(test_probs * (1 + shock / 100.0), 0, 0.99)
    stressed_default = stressed_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Approval Rate", f"{approved_mask.mean():.1%}")
    c2.metric("Base Default Rate", f"{base_default:.1%}")
    c3.metric(f"Stressed Default (+{shock}%)", f"{stressed_default:.1%}", delta=f"+{stressed_default - base_default:.1%}")

    fig3, ax3 = plt.subplots(figsize=(8, 3))
    fig3.patch.set_facecolor('#1C2541')
    ax3.set_facecolor('#1C2541')
    ax3.hist(test_scores, bins=30, color="#10B981", alpha=0.7)
    ax3.axvline(cutoff, color="#EF4444", linestyle="--", linewidth=2)
    ax3.set_xlabel("Credit Score", color="#E2E8F0")
    ax3.tick_params(colors="#E2E8F0")
    st.pyplot(fig3)

elif menu == "06 · PSI Stability Monitor":
    st.markdown("## Population Stability Index (PSI)")
    bins = np.linspace(300, 850, 11)
    train_pct, _ = np.histogram(train_scores, bins=bins)
    test_pct, _ = np.histogram(test_scores, bins=bins)
    train_pct = np.maximum(train_pct / train_pct.sum(), 0.0001)
    test_pct = np.maximum(test_pct / test_pct.sum(), 0.0001)
    psi = np.sum((test_pct - train_pct) * np.log(test_pct / train_pct))
    status = "🟢 STABLE" if psi < 0.1 else ("🟠 MONITOR" if psi < 0.25 else "🔴 ALERT")
    st.metric("PSI Value", f"{psi:.4f}")
    st.subheader(status)

elif menu == "07 · Cohorts & Risk Bands":
    st.markdown("## Risk Band & Segment Default Analysis")
    df_cohort = X_test.copy()
    df_cohort["default"] = y_test
    df_cohort["dti_band"] = pd.cut(df_cohort["dti"], bins=[0, 0.3, 0.45, 0.6, 1.0], labels=["<30%", "30-45%", "45-60%", ">60%"])
    band = df_cohort.groupby("dti_band", observed=False)["default"].agg(["count", "mean"]).reset_index()
    band["mean"] = (band["mean"] * 100).round(1)
    st.dataframe(band, use_container_width=True)

    fig4, ax4 = plt.subplots(figsize=(7, 3))
    fig4.patch.set_facecolor('#1C2541')
    ax4.set_facecolor('#1C2541')
    ax4.bar(band["dti_band"].astype(str), band["mean"], color="#38BDF8")
    ax4.set_ylabel("Default Rate (%)", color="#E2E8F0")
    ax4.tick_params(colors="#E2E8F0")
    st.pyplot(fig4)

elif menu == "08 · Model Card & Governance":
    st.markdown("## Model Card, Compliance & Limitations")
    st.markdown("""
    - **Algorithm**: Logistic Regression on WoE-encoded features.
    - **Explainability**: Linear SHAP equivalent (`coef × (x − mean)`).
    - **Expected Loss**: `EL = PD × LGD × EAD`, with user-adjustable LGD.
    - **Stress Testing**: Macro shock slider simulates interest-rate/DTI pressure.
    - **Privacy (POPIA)**: Synthetic SA-style data only; no real individual bureau records stored.
    - **NCA Governance**: Affordability checks and adverse action reason codes included.
    """)

st.divider()
st.caption("ScoreLens · South African Credit Risk Intelligence · Built with WoE + Logistic Regression")




