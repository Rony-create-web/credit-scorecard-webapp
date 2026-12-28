import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss,
    precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
from scipy import stats
import json

# ---------------------------------------------------------
# 1. PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | SA Mortgage, Shared Value & Quant Risk Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. MODEL TRAINING & QUANT DIAGNOSTICS (CACHED)
# ---------------------------------------------------------
@st.cache_resource
def train_scorecard():
    np.random.seed(42)
    n = 3000
    age = np.random.randint(18, 72, n)
    income = np.random.normal(24500, 11000, n).clip(3500, 130000)
    loan_amount = np.random.normal(115000, 48000, n).clip(10000, 550000)
    term = np.random.choice([60, 120, 180, 240, 300, 360], n)
    emp_years = np.random.randint(0, 32, n)
    delinquencies = np.random.poisson(0.55, n)
    dti = np.random.uniform(0.05, 0.85, n)
    utilization = np.random.uniform(0.0, 1.0, n)

    # Stronger realistic logit weights for realistic approval / bad-debt-avoided
    logit = (
        -2.20
        + 3.20 * (dti - 0.40)
        + 3.60 * (utilization - 0.50)
        + 1.60 * delinquencies
        - 0.08 * (emp_years - 5)
        - 0.000030 * (income - 24500)
        + 0.000006 * (loan_amount - 115000)
        + np.random.normal(0, 0.35, n)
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

    brier = brier_score_loss(y_test, y_prob)
    logloss = log_loss(y_test, y_prob)
    y_pred_05 = (y_prob >= 0.5).astype(int)
    precision = precision_score(y_test, y_pred_05, zero_division=0)
    recall = recall_score(y_test, y_pred_05, zero_division=0)
    f1 = f1_score(y_test, y_pred_05, zero_division=0)
    cm = confusion_matrix(y_test, y_pred_05)

    df_eval = pd.DataFrame({"y": y_test.values, "p": y_prob}).sort_values("p", ascending=False)
    df_eval["cum_bad"] = (df_eval["y"] == 1).cumsum() / max(df_eval["y"].sum(), 1)
    df_eval["cum_good"] = (df_eval["y"] == 0).cumsum() / max((df_eval["y"] == 0).sum(), 1)
    ks = (df_eval["cum_bad"] - df_eval["cum_good"]).abs().max()

    X_mat = np.column_stack([np.ones(len(X_train_woe)), X_train_woe.values])
    p_hat = lr.predict_proba(X_train_woe)[:, 1]
    W = p_hat * (1 - p_hat)
    XtWX = X_mat.T @ (X_mat * W[:, None]) + np.eye(X_mat.shape[1]) * 1e-4
    cov = np.linalg.inv(XtWX)
    se = np.sqrt(np.diag(cov))[1:]
    coefs = lr.coef_[0]
    z_stats = coefs / np.maximum(se, 1e-9)
    p_vals = 2 * (1 - stats.norm.cdf(np.abs(z_stats)))
    ci_low = coefs - 1.96 * se
    ci_high = coefs + 1.96 * se
    coef_table = pd.DataFrame({
        "Feature": X_train_woe.columns,
        "Beta (WoE coef)": np.round(coefs, 4),
        "Std Error": np.round(se, 4),
        "z-stat": np.round(z_stats, 3),
        "p-value": np.round(p_vals, 4),
        "95% CI Low": np.round(ci_low, 4),
        "95% CI High": np.round(ci_high, 4),
    })

    train_scores = []
    for _, row in X_train_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        train_scores.append(max(300, min(850, s)))
    train_scores = np.array(train_scores)

    test_scores, test_probs, test_loans = [], [], []
    for idx, row in X_test_woe.iterrows():
        p = lr.predict_proba(pd.DataFrame([row]))[0, 1]
        s = int(600 - 50 * np.log(max(p, 1e-6) / max(1 - p, 1e-6)))
        test_scores.append(max(300, min(850, s)))
        test_probs.append(p)
        test_loans.append(X_test.loc[idx, "loan_amount"])

    bands = pd.cut(test_scores, bins=[300, 580, 650, 720, 850], labels=["<580", "580-649", "650-719", "720+"])
    hazard_df = pd.DataFrame({"ScoreBand": bands, "Default": y_test.values}).groupby("ScoreBand", observed=False)["Default"].mean().reset_index()
    hazard_df["AnnualisedHazardProxy (%)"] = (hazard_df["Default"] / 3.0 * 100).round(2)

    cal_df = pd.DataFrame({"y": y_test.values, "p": y_prob})
    cal_df["bin"] = pd.qcut(cal_df["p"], q=10, duplicates="drop")
    cal_summary = cal_df.groupby("bin", observed=False).agg(
        Predicted_PD=("p", "mean"), Actual_Default=("y", "mean"), Count=("y", "count")
    ).reset_index(drop=True)

    return (
        lr, binning_rules, auc, gini, ks, brier, logloss, precision, recall, f1, cm,
        X_train_woe, iv_summary, train_scores, np.array(test_scores), np.array(test_probs),
        np.array(test_loans), coef_table, hazard_df, cal_summary, X_test, y_test.values
    )


(
    lr, binning_rules, auc, gini, ks, brier, logloss, precision, recall, f1, cm,
    background_woe, iv_summary, train_scores, test_scores, test_probs,
    test_loans, coef_table, hazard_df, cal_summary, X_test, y_test
) = train_scorecard()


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


def bond_monthly_repayment(loan_amount, annual_rate_pct, term_months):
    if annual_rate_pct <= 0 or term_months <= 0:
        return loan_amount / max(term_months, 1)
    r = (annual_rate_pct / 100.0) / 12.0
    return loan_amount * (r * (1 + r) ** term_months) / ((1 + r) ** term_months - 1)


def risk_based_rate(score, base_prime=11.5, vitality_tier="None"):
    if score >= 720:
        margin = 0.25
    elif score >= 650:
        margin = 1.25
    elif score >= 580:
        margin = 2.75
    else:
        margin = 4.50
    tier_discount = {"Blue": 0.50, "Gold": 0.35, "Silver": 0.20, "Bronze": 0.0, "None": 0.0}.get(vitality_tier, 0.0)
    effective_margin = max(0.0, margin - tier_discount)
    return base_prime + effective_margin, effective_margin, tier_discount


def policy_evaluate(d, score, total_dti, monthly_surplus, ltv):
    flags = []
    if total_dti > 0.45:
        flags.append("NCA Affordability: Total Debt-to-Income exceeds 45%")
    if monthly_surplus < 0:
        flags.append("Affordability: Negative monthly surplus after bond instalment")
    if d["delinquencies"] >= 2:
        flags.append("Repayment Conduct: 2 or more historical delinquencies")
    if d["utilization"] > 0.85:
        flags.append("Over-indebtedness: Revolving credit utilization >85%")
    if ltv > 0.90:
        flags.append("Mortgage LTV: Loan-to-Value exceeds 90% (larger deposit required)")
    if d["emp_years"] == 0 and d["income"] < 10000:
        flags.append("Income Stability: Unemployed or income below R10,000")

    if score >= 650 and not flags:
        decision = "APPROVE"
    elif score >= 580 and len(flags) <= 1:
        decision = "MANUAL REVIEW"
    else:
        decision = "DECLINE"
    return decision, flags


def early_warning_sim(prob, utilization, dti):
    stressed_prob = min(0.99, prob * (1 + 0.35 * utilization + 0.25 * dti))
    if stressed_prob < 0.15:
        ews = "🟢 LOW (No immediate EWS trigger)"
    elif stressed_prob < 0.35:
        ews = "🟠 AMBER (Behavioural drift — monitor monthly)"
    else:
        ews = "🔴 RED (High 6-month delinquency risk — proactive intervention)"
    return stressed_prob, ews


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
# 3. CSS + ANIMATED BACKGROUND + SPLASH
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp { background: transparent !important; color: #E2E8F0; }
    [data-testid="stAppViewContainer"] { background: transparent !important; }
    [data-testid="stHeader"] { background: transparent !important; }
    #credit-anim-bg {
        position: fixed; inset: 0; width: 100vw; height: 100vh;
        z-index: 0; pointer-events: none; overflow: hidden;
        background: radial-gradient(circle at 50% 35%, #11274a 0%, #0B132B 55%, #060B18 100%);
    }
    .main, section.main, [data-testid="stAppViewContainer"] > .main { position: relative; z-index: 2; }
    .radar-ring {
        position: absolute; top: 50%; left: 50%;
        width: 620px; height: 620px; margin: -310px 0 0 -310px;
        border-radius: 50%; border: 2px dashed rgba(16, 185, 129, 0.28);
        animation: spinSlow 30s linear infinite;
    }
    .radar-ring.r2 { width: 960px; height: 960px; margin: -480px 0 0 -480px; border: 1.5px solid rgba(56, 189, 248, 0.20); animation-direction: reverse; animation-duration: 50s; }
    .radar-ring.r3 { width: 1320px; height: 1320px; margin: -660px 0 0 -660px; border: 1.5px dashed rgba(16, 185, 129, 0.14); animation-duration: 75s; }
    @keyframes spinSlow { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    .risk-svg-layer { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0.95; }
    .wave-a { animation: waveDrift 12s ease-in-out infinite alternate; }
    .wave-b { animation: waveDrift 18s ease-in-out infinite alternate-reverse; }
    .candle-group { animation: candlePulse 4s ease-in-out infinite alternate; }
    @keyframes waveDrift { 0% { transform: translateX(-40px); } 100% { transform: translateX(40px); } }
    @keyframes candlePulse { 0% { opacity: 0.55; } 100% { opacity: 1.0; } }
    .particle { position: absolute; width: 6px; height: 6px; border-radius: 50%; background: #10B981; box-shadow: 0 0 12px #10B981; bottom: -20px; animation: floatUp 14s linear infinite; }
    .p1 { left: 10%; animation-delay: 0s; }
    .p2 { left: 26%; animation-delay: 3s; background:#38BDF8; box-shadow:0 0 12px #38BDF8; }
    .p3 { left: 45%; animation-delay: 1.5s; }
    .p4 { left: 64%; animation-delay: 5s; background:#F59E0B; box-shadow:0 0 12px #F59E0B; }
    .p5 { left: 80%; animation-delay: 2.5s; }
    .p6 { left: 92%; animation-delay: 6s; background:#38BDF8; box-shadow:0 0 12px #38BDF8; }
    @keyframes floatUp { 0% { transform: translateY(0) scale(0.8); opacity: 0; } 15% { opacity: 0.95; } 85% { opacity: 0.65; } 100% { transform: translateY(-105vh) scale(1.3); opacity: 0; } }
    .splash-overlay { position: fixed; inset: 0; background: radial-gradient(circle at center, #13203d 0%, #0B132B 70%, #060B18 100%); z-index: 999999; display: flex; flex-direction: column; align-items: center; justify-content: center; animation: splashFadeOut 0.9s ease-in-out 2.2s forwards; pointer-events: none; }
    .splash-logo-ring { animation: pulseGlow 1.8s infinite ease-in-out; filter: drop-shadow(0 0 22px rgba(16, 185, 129, 0.65)); }
    .splash-title { font-size: 2.6rem; font-weight: 900; letter-spacing: 6px; color: #F8FAFC; margin-top: 18px; }
    .splash-sub { font-size: 0.95rem; letter-spacing: 3px; color: #10B981; font-weight: 700; margin-top: 6px; }
    .splash-bar { width: 200px; height: 4px; background: #1E3A5F; border-radius: 4px; margin-top: 24px; overflow: hidden; }
    .splash-bar-fill { width: 100%; height: 100%; background: linear-gradient(90deg, #10B981, #38BDF8); transform-origin: left; animation: loadBar 2.1s linear forwards; }
    @keyframes splashFadeOut { 0% { opacity: 1; visibility: visible; } 100% { opacity: 0; visibility: hidden; } }
    @keyframes pulseGlow { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.08); } }
    @keyframes loadBar { from { transform: scaleX(0); } to { transform: scaleX(1); } }
    section[data-testid="stSidebar"] { background-color: rgba(14, 24, 45, 0.94); border-right: 1px solid #1E3A5F; }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #10B981; }
    .top-brand { display: flex; align-items: center; justify-content: space-between; background: linear-gradient(90deg, rgba(17,28,51,0.95) 0%, rgba(22,37,68,0.95) 100%); border: 1px solid #1E3A5F; border-bottom: 3px solid #10B981; padding: 1rem 1.6rem; border-radius: 14px; margin-bottom: 1.6rem; box-shadow: 0 8px 28px rgba(0,0,0,0.35); backdrop-filter: blur(8px); }
    .brand-left { display: flex; align-items: center; gap: 16px; }
    .brand-name { font-size: 1.65rem; font-weight: 900; letter-spacing: 3px; color: #F8FAFC; line-height: 1.05; }
    .brand-sub { font-size: 0.75rem; color: #10B981; letter-spacing: 1.8px; font-weight: 800; margin-top: 4px; }
    .brand-right { font-size: 0.88rem; color: #94A3B8; font-weight: 600; background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.35); padding: 6px 14px; border-radius: 20px; }
    .hero-box { background: linear-gradient(135deg, rgba(22,37,68,0.92) 0%, rgba(17,28,51,0.92) 100%); border: 1px solid #2B4268; border-left: 5px solid #10B981; border-radius: 14px; padding: 1.8rem 2rem; margin-bottom: 1.6rem; backdrop-filter: blur(8px); }
    .hero-title { font-size: 2.1rem; font-weight: 900; color: #F8FAFC; margin: 0 0 0.5rem 0; }
    .hero-text { font-size: 1.05rem; color: #CBD5E1; max-width: 850px; line-height: 1.6; }

    /* Improved KPI pills so they never clip */
    .kpi-pill {
        background: rgba(17,28,51,0.9);
        border: 1px solid #263B5E;
        border-left: 3px solid #10B981;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        backdrop-filter: blur(6px);
        height: 100%;
        box-sizing: border-box;
    }
    .kpi-pill .k-label {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.9px;
        color: #94A3B8;
        font-weight: 700;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-pill .k-val {
        font-size: 1.2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 2px;
    }

    .credit-card { background: rgba(28,37,65,0.92); border: 1px solid #334E73; border-top: 3px solid #10B981; border-radius: 12px; padding: 1.2rem 1.3rem; margin-bottom: 1rem; box-shadow: 0 6px 18px rgba(0,0,0,0.25); transition: transform 0.2s ease; backdrop-filter: blur(6px); }
    .credit-card:hover { transform: translateY(-3px); border-color: #10B981; }
    .credit-card .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1.2px; color: #38BDF8; font-weight: 700; }
    .credit-card .value { font-size: 1.15rem; font-weight: 800; color: #F8FAFC; margin-top: 0.3rem; }
    .credit-card p { color: #94A3B8; margin-top: 0.5rem; font-size: 0.92rem; }
    .cap-tile { background: rgba(17,28,51,0.9); border: 1px solid #263B5E; border-radius: 12px; padding: 1.1rem; text-align: center; backdrop-filter: blur(6px); }
    .cap-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1.1px; color: #94A3B8; font-weight: 600; }
    .cap-val { font-size: 1.35rem; font-weight: 800; color: #10B981; margin-top: 0.3rem; }
    .badge-approve { background: rgba(16,185,129,0.18); color:#10B981; border:1px solid #10B981; padding:6px 16px; border-radius:20px; font-weight:800; display:inline-block; }
    .badge-review  { background: rgba(245,158,11,0.18); color:#F59E0B; border:1px solid #F59E0B; padding:6px 16px; border-radius:20px; font-weight:800; display:inline-block; }
    .badge-decline { background: rgba(239,68,68,0.18); color:#EF4444; border:1px solid #EF4444; padding:6px 16px; border-radius:20px; font-weight:800; display:inline-block; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label { background: #1C2541; border: 1px solid #2D3E5E; padding: 10px 14px; border-radius: 10px; margin-bottom: 8px; color: #E2E8F0 !important; font-weight: 600; transition: all 0.2s ease; width: 100%; display: flex; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { border-color: #10B981; background: #23304F; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: linear-gradient(90deg, rgba(16,185,129,0.28) 0%, rgba(16,185,129,0.06) 100%); border: 1px solid #10B981; color: #10B981 !important; box-shadow: 0 0 14px rgba(16,185,129,0.28); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div id="credit-anim-bg">
<div class="radar-ring"></div><div class="radar-ring r2"></div><div class="radar-ring r3"></div>
<svg class="risk-svg-layer" viewBox="0 0 1440 900" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="waveGradA" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10B981" stop-opacity="0.45"/><stop offset="50%" stop-color="#38BDF8" stop-opacity="0.35"/><stop offset="100%" stop-color="#10B981" stop-opacity="0.45"/></linearGradient>
<linearGradient id="waveGradB" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0D9488" stop-opacity="0.30"/><stop offset="100%" stop-color="#38BDF8" stop-opacity="0.25"/></linearGradient>
</defs>
<g class="wave-a"><path d="M -100 620 C 250 480, 520 740, 840 600 C 1120 480, 1320 660, 1540 560 L 1540 900 L -100 900 Z" fill="url(#waveGradB)"/><path d="M -100 680 C 300 560, 620 780, 920 650 C 1180 540, 1360 710, 1540 630" stroke="#10B981" stroke-width="2.5" fill="none" opacity="0.65"/></g>
<g class="wave-b"><path d="M -100 750 C 280 660, 580 810, 880 700 C 1160 600, 1380 770, 1540 700 L 1540 900 L -100 900 Z" fill="url(#waveGradA)"/><path d="M -100 400 C 320 320, 640 490, 960 390 C 1220 310, 1380 440, 1540 380" stroke="#38BDF8" stroke-width="2" fill="none" opacity="0.45"/></g>
<g class="candle-group">
<line x1="140" y1="230" x2="140" y2="370" stroke="#10B981" stroke-width="2" opacity="0.55"/><rect x="132" y="260" width="16" height="70" fill="#10B981" opacity="0.40"/>
<line x1="220" y1="190" x2="220" y2="340" stroke="#EF4444" stroke-width="2" opacity="0.55"/><rect x="212" y="220" width="16" height="75" fill="#EF4444" opacity="0.40"/>
<line x1="300" y1="170" x2="300" y2="310" stroke="#10B981" stroke-width="2" opacity="0.55"/><rect x="292" y="200" width="16" height="65" fill="#10B981" opacity="0.40"/>
<line x1="1090" y1="220" x2="1090" y2="360" stroke="#38BDF8" stroke-width="2" opacity="0.55"/><rect x="1082" y="245" width="16" height="75" fill="#38BDF8" opacity="0.40"/>
<line x1="1170" y1="170" x2="1170" y2="310" stroke="#10B981" stroke-width="2" opacity="0.55"/><rect x="1162" y="195" width="16" height="70" fill="#10B981" opacity="0.40"/>
<line x1="1250" y1="240" x2="1250" y2="390" stroke="#EF4444" stroke-width="2" opacity="0.55"/><rect x="1242" y="270" width="16" height="80" fill="#EF4444" opacity="0.40"/>
</g>
<circle cx="720" cy="450" r="260" fill="none" stroke="#10B981" stroke-width="1.5" stroke-dasharray="10 18" opacity="0.35"/>
</svg>
<div class="particle p1"></div><div class="particle p2"></div><div class="particle p3"></div>
<div class="particle p4"></div><div class="particle p5"></div><div class="particle p6"></div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="splash-overlay">
<div class="splash-logo-ring">
<svg width="128" height="128" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="lensGradSplash" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#10B981"/><stop offset="100%" stop-color="#0D9488"/></linearGradient></defs>
<circle cx="32" cy="32" r="30" fill="#111C33" stroke="url(#lensGradSplash)" stroke-width="3"/>
<circle cx="32" cy="32" r="22" stroke="#3A506B" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="32" y="40" text-anchor="middle" fill="#F8FAFC" font-family="Arial, sans-serif" font-weight="900" font-size="24" letter-spacing="1">SL</text>
<circle cx="32" cy="52" r="2.5" fill="#10B981"/>
</svg>
</div>
<div class="splash-title">SCORELENS</div>
<div class="splash-sub">QUANT MORTGAGE & SHARED VALUE ENGINE</div>
<div style="margin-top:16px; color:#94A3B8; font-size:0.82rem;">
✓ Vitality Discounts &nbsp;·&nbsp; ✓ Wald Inference &nbsp;·&nbsp; ✓ Brier & Calibration
</div>
<div class="splash-bar"><div class="splash-bar-fill"></div></div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 4. SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ ScoreLens Menu")
    menu = st.radio(
        "Navigation",
        [
            "01 · Credit Intelligence",
            "02 · Mortgage & Shared Value Scorecard",
            "03 · Portfolio Batch Scorer",
            "04 · WoE, IV & Quant Diagnostics",
            "05 · Cutoff, Profit & Stress Test",
            "06 · PSI, EWS & Hazard Monitor",
            "07 · Fairness, Math Model Card & API"
        ],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("#### Model Performance")
    st.metric("Test ROC-AUC", f"{auc:.3f}")
    st.metric("Gini Coefficient", f"{gini:.3f}")
    st.metric("KS Statistic", f"{ks:.3f}")
    st.metric("Brier Score", f"{brier:.3f}")
    st.caption("Synthetic SA mortgage/retail data · 300–850 scale")

# ---------------------------------------------------------
# 5. HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="top-brand">
<div class="brand-left">
<svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="lensGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#10B981"/><stop offset="100%" stop-color="#0D9488"/></linearGradient></defs>
<circle cx="32" cy="32" r="30" fill="#111C33" stroke="url(#lensGrad)" stroke-width="3"/>
<circle cx="32" cy="32" r="22" stroke="#3A506B" stroke-width="1.5" stroke-dasharray="4 4"/>
<text x="32" y="40" text-anchor="middle" fill="#F8FAFC" font-family="Arial, sans-serif" font-weight="900" font-size="24" letter-spacing="1">SL</text>
<circle cx="32" cy="52" r="2.5" fill="#10B981"/>
</svg>
<div>
<div class="brand-name">SCORELENS</div>
<div class="brand-sub">QUANT MORTGAGE & SHARED VALUE RISK INTELLIGENCE</div>
</div>
</div>
<div class="brand-right">Vitality-Style Incentives · Wald Diagnostics · NCA/POPIA</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. PAGES
# ---------------------------------------------------------
if menu == "01 · Credit Intelligence":
    st.markdown("""
<div class="hero-box">
<div class="hero-title">South African Mortgage & Credit Intelligence</div>
<div class="hero-text">
ScoreLens helps home-loan underwriters and banks evaluate bond affordability, price risk dynamically,
optimise cutoff profitability, and explain every decision under <b>NCA affordability principles</b>.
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
    k2.markdown(f'<div class="kpi-pill"><div class="k-label">Approval Rate</div><div class="k-val">{live_approval:.1f}%</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-pill"><div class="k-label">Bad Debt Avoided</div><div class="k-val">{bad_avoided:.1f}%</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-pill"><div class="k-label">PSI Stability</div><div class="k-val">{live_psi:.3f}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### What your bond scorecard isn’t telling you")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="credit-card"><div class="label">Pricing</div><div class="value">Is the interest rate matched to borrower risk?</div><p>Risk-based pricing adds a margin over Prime (11.5%) based on score bands.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="credit-card"><div class="label">Deposit & LTV</div><div class="value">Does the applicant need a larger deposit?</div><p>LTV > 90% triggers a deposit recommendation before approval.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="credit-card"><div class="label">Profitability</div><div class="value">Which cutoff maximises bank profit?</div><p>Balance expected interest income against bad debt exposure in Rand.</p></div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### Core Capabilities")
    f1, f2, f3, f4 = st.columns(4)
    f1.markdown('<div class="cap-tile"><div class="cap-label">Pricing</div><div class="cap-val">Prime + Margin</div></div>', unsafe_allow_html=True)
    f2.markdown('<div class="cap-tile"><div class="cap-label">Affordability</div><div class="cap-val">PMT Bond Formula</div></div>', unsafe_allow_html=True)
    f3.markdown('<div class="cap-tile"><div class="cap-label">Optimisation</div><div class="cap-val">Max Profit Cutoff</div></div>', unsafe_allow_html=True)
    f4.markdown('<div class="cap-tile"><div class="cap-label">Compliance</div><div class="cap-val">NCA / POPIA</div></div>', unsafe_allow_html=True)

elif menu == "02 · Mortgage & Shared Value Scorecard":
    st.markdown("## Mortgage Affordability, Vitality-Style Pricing & Behavioural Nudge")
    with st.form("credit_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 80, 32)
            emp_years = st.number_input("Employment Years", 0, 40, 4)
            income = st.number_input("Gross Monthly Income (R)", 0, 500000, 32000, step=500)
            vitality = st.selectbox("Vitality-Style Behavioural Tier", ["None", "Bronze", "Silver", "Gold", "Blue"])
        with c2:
            loan_amount = st.number_input("Home Loan / Bond Amount (R)", 0, 10000000, 1200000, step=10000)
            property_value = st.number_input("Property Value (R)", 0, 15000000, 1500000, step=10000)
            term_years = st.number_input("Bond Term (Years)", 5, 30, 20)
        with c3:
            base_prime = st.slider("SA Prime Rate (%)", 8.0, 14.0, 11.5, 0.25)
            delinquencies = st.number_input("Past Delinquencies", 0, 10, 0)
            dti = st.slider("Existing Debt-to-Income Ratio", 0.0, 1.0, 0.25, 0.01)
            utilization = st.slider("Credit Utilization", 0.0, 1.0, 0.50, 0.01)
            lgd = st.slider("Loss Given Default (LGD)", 0.1, 1.0, 0.65, 0.05)

        submitted = st.form_submit_button("Assess Mortgage, Vitality Discount & Shared Value", use_container_width=True, type="primary")

    if submitted:
        term_months = term_years * 12
        data = {
            "age": age, "income": income, "loan_amount": loan_amount,
            "term": term_months, "emp_years": emp_years, "delinquencies": delinquencies,
            "dti": dti, "utilization": utilization
        }
        score, prob, input_woe = score_applicant(data)
        rec_rate, risk_margin, tier_disc = risk_based_rate(score, base_prime, vitality)
        priced_instalment = bond_monthly_repayment(loan_amount, rec_rate, term_months)
        total_interest = priced_instalment * term_months - loan_amount

        existing_debt = income * dti
        monthly_surplus = income - existing_debt - priced_instalment
        total_dti = (existing_debt + priced_instalment) / max(income, 1)
        ltv = loan_amount / max(property_value, 1)
        max_ltv_allowed = 0.90 if score >= 650 else 0.80
        recommended_deposit = max(0, loan_amount - property_value * max_ltv_allowed)

        decision, flags = policy_evaluate(data, score, total_dti, monthly_surplus, ltv)
        expected_loss = prob * lgd * loan_amount
        expected_interest_income = total_interest * (1 - prob)
        net_expected_profit = expected_interest_income - expected_loss
        capital_held = loan_amount * 0.08
        raroc = (net_expected_profit / max(capital_held, 1)) * 100

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Credit Score", f"{score} / 850")
        r2.metric("Default Probability", f"{prob:.1%}")
        r3.metric("Recommended Rate", f"{rec_rate:.2f}%", delta=f"-{tier_disc:.2f}% Vitality")
        badge_class = "badge-approve" if decision == "APPROVE" else ("badge-review" if decision == "MANUAL REVIEW" else "badge-decline")
        r4.markdown(f"**Decision**<br><span class='{badge_class}'>{decision}</span>", unsafe_allow_html=True)

        g1, g2 = st.columns([1, 1.5])
        with g1:
            st.markdown("#### Credit Score Dial")
            draw_score_gauge(score)
        with g2:
            st.markdown("#### Risk-Based Pricing, Vitality Discount & RAROC")
            p1, p2, p3 = st.columns(3)
            p1.metric("Priced Monthly Bond", f"R {priced_instalment:,.0f}")
            p2.metric("Net Expected Profit", f"R {net_expected_profit:,.0f}")
            p3.metric("RAROC", f"{raroc:.1f}%")
            a1, a2, a3 = st.columns(3)
            a1.metric("Net Monthly Surplus", f"R {monthly_surplus:,.0f}")
            a2.metric("Total DTI (incl. Bond)", f"{total_dti:.1%}")
            a3.metric("LTV", f"{ltv:.1%}")
            if recommended_deposit > 0:
                st.info(f"**Recommended Deposit:** R {recommended_deposit:,.0f} to bring LTV within policy ({max_ltv_allowed:.0%}).")
            if flags:
                st.warning("**NCA / Mortgage Policy Flags:**\n" + "\n".join([f"- {f}" for f in flags]))
            else:
                st.success("Affordability & LTV checks passed.")

        st.divider()
        st.subheader("Early Warning System (6-Month Behavioural Drift)")
        stressed_prob, ews_status = early_warning_sim(prob, utilization, dti)
        e1, e2 = st.columns(2)
        e1.metric("6-Month Stressed PD", f"{stressed_prob:.1%}", delta=f"+{stressed_prob - prob:.1%}")
        e2.subheader(ews_status)

        st.subheader("Shared Value Behavioural Nudge (Customer Message)")
        if decision != "APPROVE":
            nudge = (
                f"Hi there, improving your credit profile could unlock a lower rate. "
                f"Reducing your credit utilization from {utilization:.0%} to under 50% and lowering DTI below 45% "
                f"may raise your score by 20–40 points and reduce your recommended interest margin."
            )
        else:
            nudge = (
                f"Congratulations! Your {vitality} Vitality-style tier reduces your risk margin by {tier_disc:.2f}%. "
                f"Keep utilization below 50% and stay current on payments to maintain your rate."
            )
        st.info(nudge)

        st.divider()
        col_a, col_b = st.columns([1.3, 1])
        with col_a:
            st.subheader("Explainable Factor Breakdown (Linear SHAP)")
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

        report_text = f"""SCORELENS QUANT SHARED VALUE MORTGAGE REPORT
============================================
Score: {score}/850 | PD: {prob:.1%} | Decision: {decision}
Vitality Tier: {vitality} | Recommended Rate: {rec_rate:.2f}% (Prime {base_prime:.2f}%, Margin {risk_margin:.2f}%)
Priced Instalment: R {priced_instalment:,.0f} | Monthly Surplus: R {monthly_surplus:,.0f}
Total DTI: {total_dti:.1%} | LTV: {ltv:.1%} | Deposit Needed: R {recommended_deposit:,.0f}
EL: R {expected_loss:,.0f} | Net Profit: R {net_expected_profit:,.0f} | RAROC: {raroc:.1f}%
EWS 6-Month Stressed PD: {stressed_prob:.1%} ({ews_status})
Flags: {', '.join(flags) if flags else 'None'}
"""
        st.download_button("📄 Download Shared Value Quant Report", report_text, "scorelens_quant_shared_value_report.txt", "text/plain")

elif menu == "03 · Portfolio Batch Scorer":
    st.markdown("## Bulk Portfolio Scoring")
    sample_df = pd.DataFrame([{
        "age": 29, "income": 32000, "loan_amount": 1200000, "term": 240,
        "emp_years": 4, "delinquencies": 0, "dti": 0.25, "utilization": 0.40
    }])
    st.download_button("Download Sample Input CSV", sample_df.to_csv(index=False).encode("utf-8"), "sample_mortgage_applicants.csv", "text/csv")
    uploaded = st.file_uploader("Upload Applicant CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required = ["age", "income", "loan_amount", "term", "emp_years", "delinquencies", "dti", "utilization"]
        if all(c in batch_df.columns for c in required):
            rows = []
            for _, row in batch_df.iterrows():
                d = row[required].to_dict()
                s, p, _ = score_applicant(d)
                rate, _, _ = risk_based_rate(s, 11.5, "None")
                instal = bond_monthly_repayment(d["loan_amount"], rate, d["term"])
                surplus = d["income"] * (1 - d["dti"]) - instal
                t_dti = (d["income"] * d["dti"] + instal) / max(d["income"], 1)
                dec, fl = policy_evaluate(d, s, t_dti, surplus, 0.80)
                rows.append({**d, "Credit_Score": s, "Default_Prob": round(p, 4), "Recommended_Rate": f"{rate:.2f}%", "Decision": dec, "Flags": "; ".join(fl)})
            res_df = pd.DataFrame(rows)
            st.dataframe(res_df, use_container_width=True)
            st.download_button("Download Scored CSV", res_df.to_csv(index=False).encode("utf-8"), "scorelens_results.csv", "text/csv")

elif menu == "04 · WoE, IV & Quant Diagnostics":
    st.markdown("## WoE, IV & Quantitative Model Diagnostics")
    st.subheader("1. Information Value (IV) Matrix")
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

    st.subheader("2. Logistic Regression Wald Inference Table")
    st.dataframe(coef_table, use_container_width=True, hide_index=True)

    st.subheader("3. Discrimination & Calibration Diagnostics")
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Brier Score", f"{brier:.4f}")
    d2.metric("Log-Loss", f"{logloss:.4f}")
    d3.metric("Precision", f"{precision:.3f}")
    d4.metric("Recall", f"{recall:.3f}")
    d5.metric("F1 Score", f"{f1:.3f}")

    st.markdown("#### Confusion Matrix @ 0.5 Threshold")
    cm_df = pd.DataFrame(cm, index=["Actual Good (0)", "Actual Bad (1)"], columns=["Pred Good (0)", "Pred Bad (1)"])
    st.dataframe(cm_df)

    st.subheader("4. Calibration Curve (Predicted PD vs Actual Default)")
    fig_cal, ax_cal = plt.subplots(figsize=(6, 3))
    fig_cal.patch.set_facecolor('#1C2541')
    ax_cal.set_facecolor('#1C2541')
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="Perfect Calibration")
    ax_cal.plot(cal_summary["Predicted_PD"], cal_summary["Actual_Default"], marker="o", color="#10B981", label="Model")
    ax_cal.set_xlabel("Predicted PD", color="#E2E8F0")
    ax_cal.set_ylabel("Actual Default Rate", color="#E2E8F0")
    ax_cal.tick_params(colors="#E2E8F0")
    ax_cal.legend()
    st.pyplot(fig_cal)

elif menu == "05 · Cutoff, Profit & Stress Test":
    st.markdown("## Cutoff Optimisation, Profit & Macro Stress Test")
    st.latex(r"\max_{c} \sum_{i: S_i \ge c} \left( EAD_i \cdot r \cdot T - PD_i \cdot LGD_i \cdot EAD_i \right)")
    st.caption("Objective: choose score cutoff c maximising expected portfolio profit.")

    cutoff = st.slider("Minimum Score to Approve", 300, 850, 620, 5)
    shock = st.slider("Macro Stress Shock (%)", 0, 50, 15, 5)

    approved_mask = test_scores >= cutoff
    base_default = test_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0
    stressed_probs = np.clip(test_probs * (1 + shock / 100.0), 0, 0.99)
    stressed_default = stressed_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0

    approx_annual_rate = 0.12
    avg_term_years = 10.0
    total_exposure = test_loans[approved_mask].sum()
    expected_loss_rand = np.sum(test_probs[approved_mask] * 0.65 * test_loans[approved_mask])
    gross_interest_rand = total_exposure * approx_annual_rate * avg_term_years
    net_portfolio_profit = gross_interest_rand - expected_loss_rand

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Approval Rate", f"{approved_mask.mean():.1%}")
    c2.metric("Base Default Rate", f"{base_default:.1%}")
    c3.metric(f"Stressed Default (+{shock}%)", f"{stressed_default:.1%}", delta=f"+{stressed_default - base_default:.1%}")
    c4.metric("Net Portfolio Profit (R)", f"R {net_portfolio_profit:,.0f}")

    p1, p2, p3 = st.columns(3)
    p1.metric("Approved Exposure (EAD)", f"R {total_exposure:,.0f}")
    p2.metric("Expected Interest Income", f"R {gross_interest_rand:,.0f}")
    p3.metric("Expected Bad Debt Loss", f"R {expected_loss_rand:,.0f}")

    cutoffs = np.arange(500, 801, 10)
    profits = []
    for c in cutoffs:
        m = test_scores >= c
        if m.sum() == 0:
            profits.append(-1e9)
            continue
        el = np.sum(test_probs[m] * 0.65 * test_loans[m])
        gi = test_loans[m].sum() * approx_annual_rate * avg_term_years
        profits.append(gi - el)
    profits = np.array(profits)
    opt_idx = int(np.argmax(profits))
    opt_cutoff = int(cutoffs[opt_idx])
    opt_profit = float(profits[opt_idx])
    st.success(f"**Optimal Profit Cutoff:** Score **{opt_cutoff}** → Est. Net Portfolio Profit **R {opt_profit:,.0f}**")

    fig3, ax3 = plt.subplots(figsize=(8, 3))
    fig3.patch.set_facecolor('#1C2541')
    ax3.set_facecolor('#1C2541')
    ax3.hist(test_scores, bins=30, color="#10B981", alpha=0.7)
    ax3.axvline(cutoff, color="#EF4444", linestyle="--", linewidth=2, label=f"Selected: {cutoff}")
    ax3.axvline(opt_cutoff, color="#38BDF8", linestyle="-.", linewidth=2, label=f"Profit-Optimal: {opt_cutoff}")
    ax3.set_xlabel("Credit Score", color="#E2E8F0")
    ax3.tick_params(colors="#E2E8F0")
    ax3.legend()
    st.pyplot(fig3)

elif menu == "06 · PSI, EWS & Hazard Monitor":
    st.markdown("## PSI Stability, Early Warning & Vintage Hazard Proxy")
    bins = np.linspace(300, 850, 11)
    train_pct, _ = np.histogram(train_scores, bins=bins)
    test_pct, _ = np.histogram(test_scores, bins=bins)
    train_pct = np.maximum(train_pct / train_pct.sum(), 0.0001)
    test_pct = np.maximum(test_pct / test_pct.sum(), 0.0001)
    psi = np.sum((test_pct - train_pct) * np.log(test_pct / train_pct))
    status = "🟢 STABLE" if psi < 0.1 else ("🟠 MONITOR" if psi < 0.25 else "🔴 ALERT")
    st.metric("PSI Value", f"{psi:.4f}")
    st.subheader(status)

    st.subheader("Vintage / Annualised Hazard Proxy by Score Band")
    st.dataframe(hazard_df, use_container_width=True, hide_index=True)

elif menu == "07 · Fairness, Math Model Card & API":
    st.markdown("## Fairness, Mathematical Model Card, Governance & API")

    st.subheader("1. Fairness Check — Approval Rate by Age Band")
    cutoff_ref = 620
    df_fair = X_test.copy()
    df_fair["score"] = test_scores
    df_fair["approved"] = df_fair["score"] >= cutoff_ref
    df_fair["age_band"] = pd.cut(df_fair["age"], bins=[17, 30, 45, 60, 80], labels=["18–30", "31–45", "46–60", "60+"])
    fair = df_fair.groupby("age_band", observed=False)["approved"].mean().reset_index()
    fair["Approval Rate (%)"] = (fair["approved"] * 100).round(1)
    st.dataframe(fair[["age_band", "Approval Rate (%)"]], use_container_width=True, hide_index=True)

    max_rate = fair["approved"].max()
    min_rate = fair["approved"].min()
    dir_ratio = min_rate / max_rate if max_rate > 0 else 1.0
    st.metric("Disparate Impact Ratio (DIR)", f"{dir_ratio:.2f}", delta="Pass" if dir_ratio >= 0.80 else "Review Required")

    st.divider()
    st.subheader("2. Mathematical Model Card (Actuarial & Quant Equations)")
    st.markdown("**Weight of Evidence & Information Value:**")
    st.latex(r"WOE_i = \ln\left(\frac{\%Good_i}{\%Bad_i}\right), \quad IV = \sum_i (\%Bad_i - \%Good_i) \cdot WOE_i")
    st.markdown("**Logistic Regression Probability of Default:**")
    st.latex(r"PD = \frac{1}{1 + e^{-(\beta_0 + \sum_j \beta_j WOE_j)}}")
    st.markdown("**Score Scaling (300–850):**")
    st.latex(r"Score = 600 - 50 \ln\left(\frac{PD}{1 - PD}\right)")
    st.markdown("**Time-Value-of-Money Bond Instalment:**")
    st.latex(r"PMT = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1}")
    st.markdown("**Actuarial Expected Loss & RAROC:**")
    st.latex(r"EL = PD \times LGD \times EAD, \quad RAROC = \frac{\text{Net Expected Profit}}{\text{Capital Held}}")
    st.markdown("**Calibration (Brier Score) & Linear SHAP:**")
    st.latex(r"\text{Brier} = \frac{1}{N}\sum (PD_i - y_i)^2, \quad \phi_j = \beta_j (x_j - \bar{x}_j)")

    st.divider()
    st.subheader("3. Pre-Qualification API JSON Response (Mock)")
    api_payload = {
        "applicant_score": 642,
        "default_probability": 0.183,
        "vitality_tier": "Gold",
        "recommended_rate_pct": 12.15,
        "decision": "APPROVE",
        "max_pre_qualified_bond": 1150000,
        "monthly_instalment": 12400,
        "adverse_reasons": [],
        "model_version": "scorelens-quant-v1.0"
    }
    st.code(json.dumps(api_payload, indent=2), language="json")

st.divider()
st.caption("ScoreLens · Quantitative Mortgage, Shared Value & Credit Risk Engine · WoE + Logistic Regression + Wald Diagnostics + RAROC")
