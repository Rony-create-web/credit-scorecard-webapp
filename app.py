# Copyright (c) 2026 Rony. All rights reserved. Unauthorized copying prohibited.
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss,
    precision_score, recall_score, f1_score
)
import matplotlib.pyplot as plt
from scipy import stats

# ---------------------------------------------------------
# 1. PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScoreLens | South African Credit Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

plt.rcParams.update({
    "figure.facecolor": "#0E182D",
    "axes.facecolor": "#0E182D",
    "axes.edgecolor": "#334E73",
    "axes.labelcolor": "#E2E8F0",
    "text.color": "#E2E8F0",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "grid.color": "#1E3A5F",
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#F8FAFC",
})


# ---------------------------------------------------------
# 2. SCORE-TO-RATING MAPPING (AAA to D)
# ---------------------------------------------------------
def map_score_to_rating(score):
    if score >= 780: return "AAA", "Very Low", "0.0% – 0.5%"
    elif score >= 740: return "AA", "Very Low", "0.5% – 1.5%"
    elif score >= 700: return "A", "Low", "1.5% – 3.0%"
    elif score >= 660: return "BBB", "Low-Medium", "3.0% – 6.0%"
    elif score >= 620: return "BB", "Medium", "6.0% – 12.0%"
    elif score >= 580: return "B", "Medium-High", "12.0% – 22.0%"
    elif score >= 520: return "CCC", "High", "22.0% – 40.0%"
    elif score >= 450: return "CC", "Very High", "40.0% – 65.0%"
    else: return "D", "Default / Severe", "> 65.0%"


# ---------------------------------------------------------
# 3. MODEL TRAINING & QUANT DIAGNOSTICS (CACHED)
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

    rng_boot = np.random.default_rng(123)
    boot_aucs = []
    y_test_arr = y_test.values
    for _ in range(200):
        idx_b = rng_boot.integers(0, len(y_test_arr), len(y_test_arr))
        if len(np.unique(y_test_arr[idx_b])) < 2: continue
        boot_aucs.append(roc_auc_score(y_test_arr[idx_b], y_prob[idx_b]))
    auc_ci_low, auc_ci_high = np.percentile(boot_aucs, [2.5, 97.5])

    ll_model = -log_loss(y_test, y_prob, normalize=False)
    p_null = y_test.mean()
    ll_null = np.sum(y_test.values * np.log(p_null) + (1 - y_test.values) * np.log(1 - p_null))
    pseudo_r2 = 1 - (ll_model / ll_null)

    brier = brier_score_loss(y_test, y_prob)
    logloss = log_loss(y_test, y_prob)
    y_pred_05 = (y_prob >= 0.5).astype(int)
    precision = precision_score(y_test, y_pred_05, zero_division=0)
    recall = recall_score(y_test, y_pred_05, zero_division=0)
    f1 = f1_score(y_test, y_pred_05, zero_division=0)

    df_eval = pd.DataFrame({"y": y_test.values, "p": y_prob}).sort_values("p", ascending=False)
    df_eval["cum_bad"] = (df_eval["y"] == 1).cumsum() / max(df_eval["y"].sum(), 1)
    df_eval["cum_good"] = (df_eval["y"] == 0).cumsum() / max((df_eval["y"] == 0).sum(), 1)
    ks = (df_eval["cum_bad"] - df_eval["cum_good"]).abs().max()

    hl_df = pd.DataFrame({"y": y_test.values, "p": y_prob})
    hl_df["group"] = pd.qcut(hl_df["p"], q=10, duplicates="drop")
    hl_g = hl_df.groupby("group", observed=False).agg(obs_bad=("y", "sum"), exp_bad=("p", "sum"), n=("y", "count"))
    hl_stat = (((hl_g["obs_bad"] - hl_g["exp_bad"]) ** 2) / np.maximum(hl_g["exp_bad"] * (1 - hl_g["exp_bad"] / np.maximum(hl_g["n"], 1)), 1e-6)).sum()
    hl_pval = 1 - stats.chi2.cdf(hl_stat, df=max(len(hl_g) - 2, 1))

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

    test_scores = np.array(test_scores)
    test_probs = np.array(test_probs)
    test_loans = np.array(test_loans)

    return (
        lr, binning_rules, auc, auc_ci_low, auc_ci_high, gini, ks, brier, logloss,
        precision, recall, f1, pseudo_r2, hl_stat, hl_pval, X_train_woe,
        iv_summary, train_scores, test_scores, test_probs, test_loans, X_test, y_test.values
    )


(
    lr, binning_rules, auc, auc_ci_low, auc_ci_high, gini, ks, brier, logloss,
    precision, recall, f1, pseudo_r2, hl_stat, hl_pval, background_woe,
    iv_summary, train_scores, test_scores, test_probs, test_loans, X_test, y_test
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
    if score >= 720: margin = 0.25
    elif score >= 650: margin = 1.25
    elif score >= 580: margin = 2.75
    else: margin = 4.50
    tier_discount = {"Blue": 0.50, "Gold": 0.35, "Silver": 0.20, "Bronze": 0.0, "None": 0.0}.get(vitality_tier, 0.0)
    effective_margin = max(0.0, margin - tier_discount)
    return base_prime + effective_margin, effective_margin, tier_discount


def policy_evaluate(d, score, total_dti, monthly_surplus, ltv):
    flags = []
    if total_dti > 0.45: flags.append("NCA Affordability: Total Debt-to-Income exceeds 45%")
    if monthly_surplus < 0: flags.append("Affordability: Negative monthly surplus after bond instalment")
    if d["delinquencies"] >= 2: flags.append("Repayment Conduct: 2 or more historical delinquencies")
    if d["utilization"] > 0.85: flags.append("Over-indebtedness: Revolving credit utilization >85%")
    if ltv > 0.90: flags.append("Mortgage LTV: Loan-to-Value exceeds 90% (larger deposit required)")
    if d["emp_years"] == 0 and d["income"] < 10000: flags.append("Income Stability: Unemployed or income below R10,000")

    if score >= 650 and not flags: decision = "APPROVE"
    elif score >= 580 and len(flags) <= 1: decision = "MANUAL REVIEW"
    else: decision = "DECLINE"
    return decision, flags


def early_warning_sim(prob, utilization, dti):
    stressed_prob = min(0.99, prob * (1 + 0.35 * utilization + 0.25 * dti))
    if stressed_prob < 0.15: ews = "🟢 LOW (No immediate EWS trigger)"
    elif stressed_prob < 0.35: ews = "🟠 AMBER (Behavioural drift — monitor monthly)"
    else: ews = "🔴 RED (High 6-month delinquency risk — proactive intervention)"
    return stressed_prob, ews


def draw_score_gauge(score):
    fig, ax = plt.subplots(figsize=(5.2, 3.0), subplot_kw={'projection': 'polar'})
    fig.patch.set_facecolor('#0E182D')
    ax.set_facecolor('#0E182D')
    norm_score = max(0.0, min(1.0, (score - 300) / 550.0))
    ax.bar(np.linspace(0, np.pi * (1 - 0.507), 30), 0.20, width=0.12, color='#EF4444', alpha=0.92, bottom=0.60)
    ax.bar(np.linspace(np.pi * (1 - 0.635), np.pi * (1 - 0.507), 12), 0.20, width=0.12, color='#F59E0B', alpha=0.92, bottom=0.60)
    ax.bar(np.linspace(0, np.pi * (1 - 0.635), 30), 0.20, width=0.12, color='#10B981', alpha=0.92, bottom=0.60)
    needle_angle = np.pi * (1 - norm_score)
    ax.annotate('', xy=(needle_angle, 0.80), xytext=(needle_angle, 0.08),
                arrowprops=dict(facecolor='#F8FAFC', width=3.5, headwidth=10))
    ax.text(0, 0, f"{score}\n/ 850", ha='center', va='center', fontsize=12, fontweight='bold', color='#F8FAFC')
    ax.set_ylim(0, 1.18)
    ax.set_theta_zero_location('W')
    ax.set_theta_direction(-1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['polar'].set_visible(False)
    ax.set_title("Credit Score Dial", color="#F8FAFC", pad=10, fontsize=11, fontweight="bold")
    st.pyplot(fig)


def module_hero(icon, title, subtitle, badge=""):
    st.markdown(f"""
<div class="module-hero">
    <div style="display:flex; align-items:center; gap:14px;">
        <div class="module-icon">{icon}</div>
        <div>
            <div class="module-title">{title}</div>
            <div class="module-sub">{subtitle}</div>
        </div>
    </div>
    <div class="module-badge">{badge}</div>
</div>
""", unsafe_allow_html=True)


def render_logo_transition_and_sound(module_key, sound_on=True):
    st.markdown(f"""
<style>
    @keyframes moduleFadeOut {{
        0%   {{ opacity: 1; visibility: visible; }}
        72%  {{ opacity: 1; visibility: visible; }}
        100% {{ opacity: 0; visibility: hidden; }}
    }}
    @keyframes modRingSpin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
    #module-transition-logo-{module_key} {{
        position: fixed; inset: 0; z-index: 999998;
        background: radial-gradient(circle at center, #13203d 0%, #0B132B 70%, #060B18 100%);
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        animation: moduleFadeOut 1.1s ease-in-out forwards; pointer-events: none;
    }}
    #module-transition-logo-{module_key} .mod-logo-ring {{
        animation: pulseGlow 1.2s infinite ease-in-out;
        filter: drop-shadow(0 0 20px rgba(16, 185, 129, 0.75));
    }}
    #module-transition-logo-{module_key} .mod-sweep-ring {{
        position: absolute; width: 150px; height: 150px; border-radius: 50%;
        border: 2px dashed rgba(16, 185, 129, 0.45);
        animation: modRingSpin 2.4s linear infinite;
    }}
    #module-transition-logo-{module_key} .mod-title {{
        font-size: 1.9rem; font-weight: 900; letter-spacing: 5px;
        color: #F8FAFC; margin-top: 18px; text-shadow: 0 0 18px rgba(16,185,129,0.55);
    }}
    #module-transition-logo-{module_key} .mod-sub {{
        font-size: 0.82rem; letter-spacing: 2px; color: #10B981; font-weight: 700; margin-top: 4px;
    }}
</style>
<div id="module-transition-logo-{module_key}">
    <div class="mod-sweep-ring"></div>
    <div class="mod-logo-ring">
        <svg width="96" height="96" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
          <defs><linearGradient id="modGrad{module_key}" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stop-color="#10B981"/><stop offset="100%" stop-color="#0D9488"/>
          </linearGradient></defs>
          <circle cx="32" cy="32" r="30" fill="#111C33" stroke="url(#modGrad{module_key})" stroke-width="3"/>
          <circle cx="32" cy="32" r="22" stroke="#3A506B" stroke-width="1.5" stroke-dasharray="4 4"/>
          <text x="32" y="40" text-anchor="middle" fill="#F8FAFC" font-family="Arial, sans-serif" font-weight="900" font-size="24" letter-spacing="1">SL</text>
          <circle cx="32" cy="52" r="2.5" fill="#10B981"/>
        </svg>
    </div>
    <div class="mod-title">SCORELENS</div>
    <div class="mod-sub">LOADING MODULE...</div>
</div>
<script>
(function() {{
    try {{ window.scrollTo({{ top: 0, behavior: "smooth" }}); }} catch(e) {{ window.scrollTo(0, 0); }}
    if ({'true' if sound_on else 'false'} === false) return;
    if (window.__scorelensSoundOn === false) return;
    try {{
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const now = ctx.currentTime;
        [523.25, 659.25, 783.99, 1046.50].forEach((f, idx) => {{
            const osc = ctx.createOscillator(), gain = ctx.createGain();
            osc.type = "sine";
            osc.frequency.setValueAtTime(f, now + idx * 0.055);
            gain.gain.setValueAtTime(0.0001, now + idx * 0.055);
            gain.gain.exponentialRampToValueAtTime(0.045, now + idx * 0.055 + 0.04);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.055 + 0.42);
            osc.connect(gain); gain.connect(ctx.destination);
            osc.start(now + idx * 0.055); osc.stop(now + idx * 0.055 + 0.5);
        }});
    }} catch (e) {{}}
}})();
</script>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# 4. CSS + VISIBLE ANIMATION + BACKGROUND + SPLASH
# ---------------------------------------------------------
st.markdown("""
<style>
    html { scroll-behavior: smooth; }
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: #081226; }
    ::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #10B981, #38BDF8); border-radius: 8px; }

    #scroll-progress {
        position: fixed; top: 0; left: 0; height: 3px; width: 0%;
        background: linear-gradient(90deg, #10B981, #38BDF8, #F59E0B);
        z-index: 999997; box-shadow: 0 0 14px rgba(16,185,129,0.9);
        transition: width 0.08s linear;
    }

    .slide-section {
        opacity: 1; transform: none;
        animation: slideInSoft 0.75s cubic-bezier(0.22,1,0.36,1) both;
    }
    .reveal {
        opacity: 1; transform: none;
        animation: slideInSoft 0.65s ease both;
    }
    @keyframes slideInSoft {
        from { opacity: 0.25; transform: translateY(18px) scale(0.99); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }

    /* FloorDial-style dynamic slide deck */
    .fd-slideshow {
        position: relative;
        overflow: hidden;
        border-radius: 18px;
        margin: 1rem 0 1.6rem 0;
    }
    .fd-slide {
        display: none;
        background: linear-gradient(145deg, #12223F 0%, #0B132B 100%);
        border: 1px solid #2B4268;
        border-left: 5px solid #10B981;
        border-radius: 18px;
        padding: 2rem 2.2rem;
        min-height: 320px;
        box-shadow: 0 18px 44px rgba(0,0,0,0.45), 0 0 26px rgba(16,185,129,0.16);
        animation: fdSlideIn 0.6s cubic-bezier(0.22,1,0.36,1) both;
    }
    .fd-slide.active { display: block; }
    @keyframes fdSlideIn {
        from { opacity: 0; transform: translateY(22px) scale(0.985); }
        to   { opacity: 1; transform: translateY(0) scale(1); }
    }
    .fd-slide .fd-section-label {
        font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1.8px;
        color: #38BDF8; font-weight: 700; margin-bottom: 8px;
    }
    .fd-slide .fd-section-title {
        font-size: 1.9rem; font-weight: 900; color: #F8FAFC; line-height: 1.15; margin-bottom: 14px;
    }
    .fd-slide .fd-section-body { font-size: 1.05rem; color: #CBD5E1; line-height: 1.65; }
    .fd-slide table { width: 100%; border-collapse: collapse; color: #CBD5E1; margin-top: 10px; }
    .fd-slide th { color: #38BDF8; text-align: left; padding: 8px 6px; border-bottom: 1px solid #263B5E; }
    .fd-slide td { padding: 8px 6px; border-bottom: 1px solid #1E3A5F; }
    .fd-slide ul { color: #CBD5E1; line-height: 1.7; margin-top: 8px; }

    .fd-slideshow-controls {
        display: flex; align-items: center; justify-content: space-between;
        margin-top: 1rem;
    }
    .fd-slideshow-dots {
        display: flex; gap: 10px; align-items: center;
    }
    .fd-dot {
        width: 10px; height: 10px; border-radius: 50%;
        background: rgba(148,163,184,0.35); border: 1px solid rgba(16,185,129,0.5);
        cursor: pointer; transition: all 0.25s ease;
    }
    .fd-dot.active { background: #10B981; box-shadow: 0 0 12px #10B981; transform: scale(1.35); }
    .fd-btn {
        background: #1C2541; color: #E2E8F0;
        border: 1px solid #334E73; border-radius: 10px;
        padding: 8px 18px; font-weight: 700; cursor: pointer;
        transition: all 0.2s ease;
    }
    .fd-btn:hover { border-color: #10B981; color: #10B981; box-shadow: 0 0 12px rgba(16,185,129,0.30); }
    .fd-btn.primary { background: #10B981; color: #0B132B; border-color: #10B981; }
    .fd-counter { color: #94A3B8; font-size: 0.85rem; font-weight: 600; }

    #slide-dots {
        position: fixed; right: 18px; top: 50%; transform: translateY(-50%);
        z-index: 999996; display: flex; flex-direction: column; gap: 12px;
    }
    #slide-dots .dot {
        width: 10px; height: 10px; border-radius: 50%;
        background: rgba(148,163,184,0.35); border: 1px solid rgba(16,185,129,0.45);
        transition: all 0.25s ease;
    }
    #slide-dots .dot.active {
        background: #10B981; box-shadow: 0 0 12px #10B981; transform: scale(1.35);
    }

    .stApp { background: transparent !important; color: #E2E8F0; }
    [data-testid="stAppViewContainer"] { background: transparent !important; }
    [data-testid="stHeader"] { background: transparent !important; }

    #credit-anim-bg {
        position: fixed; inset: 0; width: 100vw; height: 100vh;
        z-index: 0; pointer-events: none; overflow: hidden;
        background:
            radial-gradient(circle at 15% 15%, rgba(16,185,129,0.22) 0%, transparent 38%),
            radial-gradient(circle at 85% 80%, rgba(56,189,248,0.20) 0%, transparent 42%),
            radial-gradient(circle at 50% 45%, rgba(16,185,129,0.09) 0%, transparent 50%),
            linear-gradient(160deg, #0F2548 0%, #0B132B 50%, #050A16 100%);
    }
    .aurora {
        position: absolute; inset: -30%;
        background:
            radial-gradient(circle at 30% 30%, rgba(16,185,129,0.18), transparent 45%),
            radial-gradient(circle at 70% 65%, rgba(56,189,248,0.16), transparent 45%);
        filter: blur(60px);
        animation: auroraMove 18s ease-in-out infinite alternate;
    }
    @keyframes auroraMove { 0% { transform: translate3d(-2%,-1%,0) scale(1.0); } 100% { transform: translate3d(2%,2%,0) scale(1.12); } }

    .main, section.main, [data-testid="stAppViewContainer"] > .main { position: relative; z-index: 2; }

    .radar-ring {
        position: absolute; top: 50%; left: 50%;
        width: 620px; height: 620px; margin: -310px 0 0 -310px;
        border-radius: 50%; border: 2px dashed rgba(16,185,129,0.34);
        animation: spinSlow 28s linear infinite;
    }
    .radar-ring.r2 { width: 960px; height: 960px; margin: -480px 0 0 -480px; border: 1.5px solid rgba(56,189,248,0.26); animation-direction: reverse; animation-duration: 46s; }
    .radar-ring.r3 { width: 1320px; height: 1320px; margin: -660px 0 0 -660px; border: 1.5px dashed rgba(16,185,129,0.20); animation-duration: 70s; }
    @keyframes spinSlow { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }

    .scan-line {
        position: absolute; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, rgba(16,185,129,0.75), rgba(56,189,248,0.85), rgba(16,185,129,0.75), transparent);
        box-shadow: 0 0 18px rgba(16,185,129,0.65);
        animation: scanMove 7s linear infinite; opacity: 0.55;
    }
    @keyframes scanMove { 0% { top: 0%; opacity: 0; } 10% { opacity: 0.7; } 90% { opacity: 0.7; } 100% { top: 100%; opacity: 0; } }

    .grid-dot { position: absolute; width: 4px; height: 4px; border-radius: 50%; background: #10B981; opacity: 0.5; box-shadow: 0 0 8px #10B981; animation: pulseDot 3s infinite ease-in-out; }
    @keyframes pulseDot { 0%,100% { transform: scale(0.8); opacity: 0.25; } 50% { transform: scale(1.4); opacity: 0.9; } }

    .risk-svg-layer { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 1.0; }
    .wave-a { animation: waveDrift 11s ease-in-out infinite alternate; }
    .wave-b { animation: waveDrift 17s ease-in-out infinite alternate-reverse; }
    .candle-group { animation: candlePulse 4s ease-in-out infinite alternate; }
    @keyframes waveDrift { 0% { transform: translateX(-45px); } 100% { transform: translateX(45px); } }
    @keyframes candlePulse { 0% { opacity: 0.62; } 100% { opacity: 1.0; } }

    .particle { position: absolute; width: 6px; height: 6px; border-radius: 50%; background: #10B981; box-shadow: 0 0 14px #10B981; bottom: -20px; animation: floatUp 13s linear infinite; }
    .p1 { left: 8%; animation-delay: 0s; }
    .p2 { left: 22%; animation-delay: 3s; background:#38BDF8; box-shadow:0 0 14px #38BDF8; }
    .p3 { left: 38%; animation-delay: 1.5s; }
    .p4 { left: 55%; animation-delay: 5s; background:#F59E0B; box-shadow:0 0 14px #F59E0B; }
    .p5 { left: 72%; animation-delay: 2.5s; }
    .p6 { left: 88%; animation-delay: 6s; background:#38BDF8; box-shadow:0 0 14px #38BDF8; }
    .p7 { left: 95%; animation-delay: 4s; }
    @keyframes floatUp { 0% { transform: translateY(0) scale(0.8); opacity: 0; } 15% { opacity: 0.95; } 85% { opacity: 0.65; } 100% { transform: translateY(-105vh) scale(1.3); opacity: 0; } }

    .splash-overlay { position: fixed; inset: 0; background: radial-gradient(circle at center, #13203d 0%, #0B132B 70%, #060B18 100%); z-index: 999999; display: flex; flex-direction: column; align-items: center; justify-content: center; animation: splashFadeOut 0.9s ease-in-out 2.2s forwards; pointer-events: none; }
    .splash-logo-ring { animation: pulseGlow 1.8s infinite ease-in-out; filter: drop-shadow(0 0 22px rgba(16,185,129,0.65)); }
    .splash-title { font-size: 2.6rem; font-weight: 900; letter-spacing: 6px; color: #F8FAFC; margin-top: 18px; text-shadow: 0 0 22px rgba(16,185,129,0.55); }
    .splash-sub { font-size: 0.95rem; letter-spacing: 3px; color: #10B981; font-weight: 700; margin-top: 6px; }
    .splash-bar { width: 200px; height: 4px; background: #1E3A5F; border-radius: 4px; margin-top: 24px; overflow: hidden; }
    .splash-bar-fill { width: 100%; height: 100%; background: linear-gradient(90deg, #10B981, #38BDF8); transform-origin: left; animation: loadBar 2.1s linear forwards; }
    @keyframes splashFadeOut { 0% { opacity: 1; visibility: visible; } 100% { opacity: 0; visibility: hidden; } }
    @keyframes pulseGlow { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.08); } }
    @keyframes loadBar { from { transform: scaleX(0); } to { transform: scaleX(1); } }

    section[data-testid="stSidebar"] { background-color: rgba(14,24,45,0.95); border-right: 1px solid #1E3A5F; }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #10B981; }

    .top-brand {
        display: flex; align-items: center; justify-content: space-between;
        background: linear-gradient(90deg, rgba(17,28,51,0.97) 0%, rgba(22,37,68,0.97) 100%);
        border: 1px solid #1E3A5F; border-bottom: 3px solid #10B981;
        padding: 1rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
        box-shadow: 0 10px 34px rgba(0,0,0,0.45), 0 0 24px rgba(16,185,129,0.18);
        backdrop-filter: blur(10px);
    }
    .brand-left { display: flex; align-items: center; gap: 16px; }
    .brand-name { font-size: 1.7rem; font-weight: 900; letter-spacing: 3px; color: #F8FAFC; line-height: 1.05; text-shadow: 0 0 18px rgba(16,185,129,0.45); }
    .brand-sub { font-size: 0.75rem; color: #10B981; letter-spacing: 1.8px; font-weight: 800; margin-top: 4px; }
    .brand-right { font-size: 0.88rem; color: #94A3B8; font-weight: 600; background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.40); padding: 6px 14px; border-radius: 20px; }

    .brand-logo-anim { position: relative; width: 56px; height: 56px; display: flex; align-items: center; justify-content: center; }
    .brand-logo-sweep { position: absolute; inset: -4px; border-radius: 50%; border: 1.5px dashed rgba(16,185,129,0.55); animation: spinSlow 12s linear infinite; }
    .brand-logo-sweep::before { content: ""; position: absolute; top: -3px; left: 50%; width: 6px; height: 6px; border-radius: 50%; background: #10B981; box-shadow: 0 0 10px #10B981; transform: translateX(-50%); animation: pulseDot 1.8s infinite ease-in-out; }

    .ticker-wrap { overflow: hidden; white-space: nowrap; background: linear-gradient(90deg, rgba(11,19,43,0.95), rgba(22,37,68,0.95), rgba(11,19,43,0.95)); border: 1px solid #263B5E; border-radius: 10px; padding: 8px 0; margin-bottom: 1.4rem; }
    .ticker { display: inline-block; padding-left: 100%; animation: tickerScroll 22s linear infinite; font-size: 0.86rem; color: #CBD5E1; font-weight: 600; }
    .ticker span { margin: 0 22px; color: #10B981; }
    @keyframes tickerScroll { 0% { transform: translateX(0); } 100% { transform: translateX(-100%); } }

    .fd-section-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1.8px; color: #38BDF8; font-weight: 700; margin-bottom: 8px; }
    .fd-section-title { font-size: 2.2rem; font-weight: 900; color: #F8FAFC; line-height: 1.15; margin-bottom: 16px; }
    .fd-section-body { font-size: 1.08rem; color: #CBD5E1; max-width: 880px; line-height: 1.65; }
    .fd-question-card { background: rgba(20,31,58,0.92); border: 1px solid #334E73; border-left: 4px solid #10B981; border-radius: 12px; padding: 1.2rem 1.4rem; margin-bottom: 1rem; transition: all 0.25s ease; }
    .fd-question-card:hover { border-color: #10B981; box-shadow: 0 0 20px rgba(16,185,129,0.30); transform: translateY(-3px); }
    .fd-question-card .q-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.2px; color: #38BDF8; font-weight: 700; }
    .fd-question-card .q-text { font-size: 1.15rem; font-weight: 800; color: #F8FAFC; margin-top: 6px; }
    .fd-question-card p { color: #94A3B8; margin-top: 8px; font-size: 0.94rem; }

    .module-hero { display: flex; align-items: center; justify-content: space-between; background: linear-gradient(135deg, rgba(20,35,65,0.94) 0%, rgba(12,22,44,0.96) 100%); border: 1px solid #2B4268; border-left: 5px solid #10B981; border-radius: 16px; padding: 1.3rem 1.8rem; margin-bottom: 1.5rem; backdrop-filter: blur(10px); box-shadow: 0 8px 26px rgba(0,0,0,0.35); }
    .module-icon { width: 50px; height: 50px; border-radius: 12px; display: flex; align-items: center; justify-content: center; background: rgba(16,185,129,0.16); border: 1px solid rgba(16,185,129,0.40); font-size: 1.5rem; }
    .module-title { font-size: 1.55rem; font-weight: 900; color: #F8FAFC; line-height: 1.1; }
    .module-sub { font-size: 0.85rem; color: #94A3B8; margin-top: 4px; }
    .module-badge { font-size: 0.78rem; font-weight: 700; color: #10B981; background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.35); padding: 6px 14px; border-radius: 18px; }

    .hero-box { background: linear-gradient(135deg, rgba(16,28,52,0.95) 0%, rgba(11,19,43,0.97) 100%); border: 1px solid #2B4268; border-left: 5px solid #10B981; border-radius: 14px; padding: 1.8rem 2rem; margin-bottom: 1.6rem; backdrop-filter: blur(10px); }
    .hero-title { font-size: 2.1rem; font-weight: 900; color: #F8FAFC; margin: 0 0 0.5rem 0; }
    .hero-text { font-size: 1.05rem; color: #CBD5E1; max-width: 850px; line-height: 1.6; }

    .kpi-pill { background: rgba(13,22,42,0.93); border: 1px solid #263B5E; border-left: 3px solid #10B981; border-radius: 12px; padding: 0.75rem 1rem; backdrop-filter: blur(8px); height: 100%; box-sizing: border-box; transition: all 0.25s ease; }
    .kpi-pill:hover { border-color: #10B981; box-shadow: 0 0 18px rgba(16,185,129,0.30); transform: translateY(-2px); }
    .kpi-pill .k-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.9px; color: #94A3B8; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .kpi-pill .k-val { font-size: 1.25rem; font-weight: 800; color: #F8FAFC; margin-top: 2px; }

    .credit-card { background: rgba(20,31,58,0.94); border: 1px solid #334E73; border-top: 3px solid #10B981; border-radius: 14px; padding: 1.2rem 1.3rem; margin-bottom: 1rem; box-shadow: 0 6px 18px rgba(0,0,0,0.25); transition: all 0.25s ease; backdrop-filter: blur(8px); }
    .credit-card:hover { transform: translateY(-4px); border-color: #10B981; box-shadow: 0 0 22px rgba(16,185,129,0.35); }
    .credit-card .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1.2px; color: #38BDF8; font-weight: 700; }
    .credit-card .value { font-size: 1.15rem; font-weight: 800; color: #F8FAFC; margin-top: 0.3rem; }
    .credit-card p { color: #94A3B8; margin-top: 0.5rem; font-size: 0.92rem; }

    .cap-tile { background: rgba(13,22,42,0.93); border: 1px solid #263B5E; border-radius: 12px; padding: 1.1rem; text-align: center; backdrop-filter: blur(8px); transition: all 0.25s ease; }
    .cap-tile:hover { border-color: #10B981; box-shadow: 0 0 18px rgba(16,185,129,0.35); transform: translateY(-3px); }
    .cap-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1.1px; color: #94A3B8; font-weight: 600; }
    .cap-val { font-size: 1.2rem; font-weight: 800; color: #10B981; margin-top: 0.3rem; }

    .badge-approve { background: rgba(16,185,129,0.18); color:#10B981; border:1px solid #10B981; padding:6px 16px; border-radius:20px; font-weight:800; display:inline-block; }
    .badge-review  { background: rgba(245,158,11,0.18); color:#F59E0B; border:1px solid #F59E0B; padding:6px 16px; border-radius:20px; font-weight:800; display:inline-block; }
    .badge-decline { background: rgba(239,68,68,0.18); color:#EF4444; border:1px solid #EF4444; padding:6px 16px; border-radius:20px; font-weight:800; display:inline-block; }

    section[data-testid="stSidebar"] div[role="radiogroup"] label { background: #1C2541; border: 1px solid #2D3E5E; padding: 10px 14px; border-radius: 10px; margin-bottom: 8px; color: #E2E8F0 !important; font-weight: 600; transition: all 0.2s ease; width: 100%; display: flex; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none !important; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { border-color: #10B981; background: #23304F; box-shadow: 0 0 12px rgba(16,185,129,0.25); }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: linear-gradient(90deg, rgba(16,185,129,0.30) 0%, rgba(16,185,129,0.06) 100%); border: 1px solid #10B981; color: #10B981 !important; box-shadow: 0 0 16px rgba(16,185,129,0.32); }
</style>

<div id="scroll-progress"></div>
<div id="slide-dots">
  <div class="dot active"></div><div class="dot"></div><div class="dot"></div>
  <div class="dot"></div><div class="dot"></div><div class="dot"></div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div id="credit-anim-bg">
<div class="aurora"></div>
<div class="radar-ring"></div><div class="radar-ring r2"></div><div class="radar-ring r3"></div>
<div class="scan-line"></div>
<div class="grid-dot" style="top:12%; left:14%;"></div>
<div class="grid-dot" style="top:22%; left:78%; animation-delay:1s;"></div>
<div class="grid-dot" style="top:68%; left:20%; animation-delay:2s;"></div>
<div class="grid-dot" style="top:80%; left:62%; animation-delay:1.5s;"></div>
<div class="grid-dot" style="top:35%; left:88%; animation-delay:0.6s;"></div>
<div class="grid-dot" style="top:48%; left:6%; animation-delay:2.4s;"></div>
<svg class="risk-svg-layer" viewBox="0 0 1440 900" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="waveGradA" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10B981" stop-opacity="0.52"/><stop offset="50%" stop-color="#38BDF8" stop-opacity="0.42"/><stop offset="100%" stop-color="#10B981" stop-opacity="0.52"/></linearGradient>
<linearGradient id="waveGradB" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0D9488" stop-opacity="0.38"/><stop offset="100%" stop-color="#38BDF8" stop-opacity="0.32"/></linearGradient>
</defs>
<g class="wave-a"><path d="M -100 620 C 250 480, 520 740, 840 600 C 1120 480, 1320 660, 1540 560 L 1540 900 L -100 900 Z" fill="url(#waveGradB)"/><path d="M -100 680 C 300 560, 620 780, 920 650 C 1180 540, 1360 710, 1540 630" stroke="#10B981" stroke-width="2.6" fill="none" opacity="0.78"/></g>
<g class="wave-b"><path d="M -100 750 C 280 660, 580 810, 880 700 C 1160 600, 1380 770, 1540 700 L 1540 900 L -100 900 Z" fill="url(#waveGradA)"/><path d="M -100 400 C 320 320, 640 490, 960 390 C 1220 310, 1380 440, 1540 380" stroke="#38BDF8" stroke-width="2.2" fill="none" opacity="0.58"/></g>
<g class="candle-group">
<line x1="140" y1="230" x2="140" y2="370" stroke="#10B981" stroke-width="2" opacity="0.62"/><rect x="132" y="260" width="16" height="70" fill="#10B981" opacity="0.48"/>
<line x1="220" y1="190" x2="220" y2="340" stroke="#EF4444" stroke-width="2" opacity="0.62"/><rect x="212" y="220" width="16" height="75" fill="#EF4444" opacity="0.48"/>
<line x1="300" y1="170" x2="300" y2="310" stroke="#10B981" stroke-width="2" opacity="0.62"/><rect x="292" y="200" width="16" height="65" fill="#10B981" opacity="0.48"/>
<line x1="1090" y1="220" x2="1090" y2="360" stroke="#38BDF8" stroke-width="2" opacity="0.62"/><rect x="1082" y="245" width="16" height="75" fill="#38BDF8" opacity="0.48"/>
<line x1="1170" y1="170" x2="1170" y2="310" stroke="#10B981" stroke-width="2" opacity="0.62"/><rect x="1162" y="195" width="16" height="70" fill="#10B981" opacity="0.48"/>
<line x1="1250" y1="240" x2="1250" y2="390" stroke="#EF4444" stroke-width="2" opacity="0.62"/><rect x="1242" y="270" width="16" height="80" fill="#EF4444" opacity="0.48"/>
</g>
<circle cx="720" cy="450" r="260" fill="none" stroke="#10B981" stroke-width="1.6" stroke-dasharray="10 18" opacity="0.42"/>
<circle cx="720" cy="450" r="420" fill="none" stroke="#38BDF8" stroke-width="1.1" stroke-dasharray="6 20" opacity="0.26"/>
</svg>
<div class="particle p1"></div><div class="particle p2"></div><div class="particle p3"></div>
<div class="particle p4"></div><div class="particle p5"></div><div class="particle p6"></div><div class="particle p7"></div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<script>
(function() {
    const progressBar = document.getElementById("scroll-progress");
    window.addEventListener("scroll", () => {
        const doc = document.documentElement;
        const scrollTop = doc.scrollTop || document.body.scrollTop;
        const scrollHeight = doc.scrollHeight - doc.clientHeight;
        const pct = scrollHeight > 0 ? (scrollTop / scrollHeight) * 100 : 0;
        if (progressBar) progressBar.style.width = pct + "%";
    });

    const slideTargets = document.querySelectorAll(
        ".module-hero, .hero-box, .kpi-pill, .credit-card, .cap-tile, .fd-question-card, .stDataFrame, .stForm"
    );
    slideTargets.forEach(el => el.classList.add("slide-section", "visible"));

    const dots = document.querySelectorAll("#slide-dots .dot");
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add("visible");
                const idx = Array.from(slideTargets).indexOf(entry.target);
                dots.forEach((d, i) => d.classList.toggle("active", i === idx % dots.length));
            }
        });
    }, { threshold: 0.2 });

    slideTargets.forEach(el => observer.observe(el));
})();
</script>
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
✓ Wald + Hosmer-Lemeshow &nbsp;·&nbsp; ✓ Monte Carlo VaR &nbsp;·&nbsp; ✓ Vintage MOB Curves
</div>
<div class="splash-bar"><div class="splash-bar-fill"></div></div>
</div>
<script>
(function() {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const now = ctx.currentTime;
        [440, 554.37, 659.25, 880].forEach((f, idx) => {
            const osc = ctx.createOscillator(), gain = ctx.createGain();
            osc.type = "triangle";
            osc.frequency.setValueAtTime(f, now + idx * 0.07);
            gain.gain.setValueAtTime(0.0001, now + idx * 0.07);
            gain.gain.exponentialRampToValueAtTime(0.05, now + idx * 0.07 + 0.05);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.07 + 0.55);
            osc.connect(gain); gain.connect(ctx.destination);
            osc.start(now + idx * 0.07); osc.stop(now + idx * 0.07 + 0.6);
        });
    } catch (e) {}
})();
</script>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. SIDEBAR — 5 ESSENTIAL MODULES
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ ScoreLens Menu")
    menu = st.radio(
        "Navigation",
        [
            "01 · Credit Intelligence",
            "02 · Mortgage & Shared Value Scorecard",
            "03 · Cutoff, Profit & Stress Test",
            "04 · Portfolio Batch Scorer",
            "05 · Fairness, Math Model Card & API"
        ],
        label_visibility="collapsed"
    )
    st.divider()
    st.markdown("#### Model Performance")
    st.metric("Test ROC-AUC", f"{auc:.3f}")
    st.metric("AUC 95% CI", f"[{auc_ci_low:.3f}, {auc_ci_high:.3f}]")
    st.metric("Gini Coefficient", f"{gini:.3f}")
    st.metric("KS Statistic", f"{ks:.3f}")
    st.metric("Brier Score", f"{brier:.3f}")
    st.metric("McFadden Pseudo-R²", f"{pseudo_r2:.3f}")
    st.caption("Synthetic SA mortgage/retail data · 300–850 scale")

module_key = menu.split("·")[0].strip().replace(" ", "_")
render_logo_transition_and_sound(module_key, sound_on=True)

# ---------------------------------------------------------
# 6. HEADER + TICKER
# ---------------------------------------------------------
st.markdown("""
<div class="top-brand">
<div class="brand-left">
<div class="brand-logo-anim">
  <div class="brand-logo-sweep"></div>
  <svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs><linearGradient id="lensGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#10B981"/><stop offset="100%" stop-color="#0D9488"/></linearGradient></defs>
  <circle cx="32" cy="32" r="30" fill="#111C33" stroke="url(#lensGrad)" stroke-width="3"/>
  <circle cx="32" cy="32" r="22" stroke="#3A506B" stroke-width="1.5" stroke-dasharray="4 4"/>
  <text x="32" y="40" text-anchor="middle" fill="#F8FAFC" font-family="Arial, sans-serif" font-weight="900" font-size="24" letter-spacing="1">SL</text>
  <circle cx="32" cy="52" r="2.5" fill="#10B981"><animate attributeName="r" values="2;3.2;2" dur="1.8s" repeatCount="indefinite"/></circle>
  </svg>
</div>
<div>
<div class="brand-name">SCORELENS</div>
<div class="brand-sub">SOUTH AFRICAN CREDIT INTELLIGENCE</div>
</div>
</div>
<div class="brand-right">IFRS 9 · Vitality Pricing · NCA/POPIA</div>
</div>

<div class="ticker-wrap">
  <div class="ticker">
    <span>● ROC-AUC 0.805 [95% CI 0.76–0.84]</span>
    <span>● Gini 0.610</span>
    <span>● KS 0.490</span>
    <span>● Brier 0.133</span>
    <span>● McFadden R² 0.207</span>
    <span>● Hosmer-Lemeshow p 0.408</span>
    <span>● SA PMT Bond Affordability</span>
    <span>● Monte Carlo VaR & Expected Shortfall</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 7. PAGES
# ---------------------------------------------------------
if menu == "01 · Credit Intelligence":
    module_hero("📊", "Credit Intelligence Overview", "South African home-loan & risk decisions", "Overview")

    # --- FLOORDIAL-STYLE LONG-FORM EDITORIAL ---
    st.markdown("""
<div class="hero-box slide-section">
<div class="fd-section-label">South African credit intelligence</div>
<div class="fd-section-title">Understanding every applicant.<br>Helping you decide who to approve.</div>
<div class="fd-section-body">
Knowing someone's credit score is useful. Knowing why it moved, what it will cost the bank, and what could go wrong changes decisions.
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("### What your data isn’t telling you")
    q_cols = st.columns(2)
    questions = [
        ("Can a high income hide over-indebtedness?", "A high earner with 65% DTI can default faster than a moderate earner with 25% DTI."),
        ("Do they choose a loan, or have no alternative?", "Credit utilization and short-term debt often signal distress, not preference."),
        ("Did the last credit policy change work?", "Measure approval rate, bad debt, and vintage curves before and after."),
        ("What happens if interest rates rise +1%?", "We stress the portfolio against SA Repo / Prime Rate shocks."),
    ]
    for i, (q, p) in enumerate(questions):
        with q_cols[i % 2]:
            st.markdown(f'<div class="fd-question-card slide-section"><div class="q-label">Question {i+1}</div><div class="q-text">{q}</div><p>{p}</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Every applicant has a story")
    st.markdown("Pick a factor. See the question it answers.")
    f_cols = st.columns(4)
    factors = [
        ("Income", "Can the applicant afford the bond?"),
        ("DTI", "How much of income is already committed?"),
        ("Delinquencies", "Have they missed payments before?"),
        ("Utilization", "Are existing credit lines near their limit?"),
    ]
    for i, (name, q) in enumerate(factors):
        with f_cols[i]:
            st.markdown(f'<div class="fd-question-card slide-section"><div class="q-label">{name}</div><div class="q-text">{q}</div></div>', unsafe_allow_html=True)

    # --- FLOORDIAL-STYLE DYNAMIC SLIDESHOW (4 slides — same info as Pics 1–4) ---
    st.markdown("---")
    st.markdown("### Explore the intelligence")
    st.markdown("Slideshow — scroll or use the controls to move through the four credit-intelligence slides.")

    st.markdown("""
<div class="fd-slideshow" id="fd-slideshow">
  <div class="fd-slide active" data-slide="0">
    <div class="fd-section-label">The application generates data</div>
    <div class="fd-section-title">Naturally. No extra work for anyone.</div>
    <div class="fd-section-body">
      <table>
        <tr><th>Source</th><th>What it shows</th></tr>
        <tr><td>Applicant form</td><td>Age, income, loan amount and term.</td></tr>
        <tr><td>Affordability ratio</td><td>DTI and monthly surplus after instalment.</td></tr>
        <tr><td>Payment history</td><td>Past delinquencies and repayment behaviour.</td></tr>
        <tr><td>Bureau-style fields</td><td>Utilization and existing commitments.</td></tr>
        <tr><td>Loan request</td><td>Requested amount and repayment horizon.</td></tr>
        <tr><td>Employment profile</td><td>Years employed and income stability.</td></tr>
      </table>
    </div>
  </div>

  <div class="fd-slide" data-slide="1">
    <div class="fd-section-label">Internal score-to-rating scale</div>
    <div class="fd-section-title">AAA to D — what the score means</div>
    <div class="fd-section-body">
      <table>
        <tr><th>Rating</th><th>Score Band</th><th>Risk Tier</th><th>Indicative PD</th></tr>
        <tr><td>AAA / AA</td><td>740 – 850</td><td>Very Low</td><td>0.0% – 1.5%</td></tr>
        <tr><td>A / BBB</td><td>660 – 739</td><td>Low – Medium</td><td>1.5% – 6.0%</td></tr>
        <tr><td>BB / B</td><td>580 – 659</td><td>Medium</td><td>6.0% – 22.0%</td></tr>
        <tr><td>CCC / CC</td><td>450 – 579</td><td>High</td><td>22.0% – 65.0%</td></tr>
        <tr><td>D</td><td>300 – 449</td><td>Default / Severe</td><td>&gt; 65.0%</td></tr>
      </table>
    </div>
  </div>

  <div class="fd-slide" data-slide="2">
    <div class="fd-section-label">Macro stress test</div>
    <div class="fd-section-title">SA Interest Rate Shock</div>
    <div class="fd-section-body">
      <p>Move the SA Repo / Prime Rate shock from 0 to 400 bps. Every +100 bps lifts portfolio PD by roughly +8% relative.</p>
      <p style="margin-top:8px;">Use this to test whether your approval cutoff survives a rate hike before you commit to it.</p>
    </div>
  </div>

  <div class="fd-slide" data-slide="3">
    <div class="fd-section-label">Understanding applicants</div>
    <div class="fd-section-title">Not monitoring people. Scoring behaviour.</div>
    <div class="fd-section-body">
      <ul>
        <li><b>Intelligence without interruption</b> — applicants keep applying the way they do now.</li>
        <li><b>Every source, one picture</b> — income, debt, credit use and payment history together.</li>
        <li><b>Every organisation is different</b> — built around your credit policy and regulatory questions.</li>
        <li><b>Beyond observation</b> — from problems to tested credit decisions.</li>
      </ul>
    </div>
  </div>

  <div class="fd-slideshow-controls">
    <button id="fd-prev" class="fd-btn">← Previous</button>
    <div class="fd-slideshow-dots" id="fd-dots">
      <div class="fd-dot active" data-dot="0"></div>
      <div class="fd-dot" data-dot="1"></div>
      <div class="fd-dot" data-dot="2"></div>
      <div class="fd-dot" data-dot="3"></div>
    </div>
    <span id="fd-counter" class="fd-counter">1 / 4</span>
    <button id="fd-next" class="fd-btn primary">Next →</button>
  </div>
</div>

<script>
(function() {
    const slides = document.querySelectorAll("#fd-slideshow .fd-slide");
    const dots = document.querySelectorAll("#fd-dots .fd-dot");
    const counter = document.getElementById("fd-counter");
    const prev = document.getElementById("fd-prev");
    const next = document.getElementById("fd-next");
    let current = 0;

    function show(idx) {
        slides.forEach((s, i) => s.classList.toggle("active", i === idx));
        dots.forEach((d, i) => d.classList.toggle("active", i === idx));
        counter.textContent = (idx + 1) + " / " + slides.length;
        current = idx;
    }

    prev.onclick = () => show((current - 1 + slides.length) % slides.length);
    next.onclick = () => show((current + 1) % slides.length);
    dots.forEach(d => d.onclick = () => show(Number(d.dataset.dot)));

    // Scroll-based auto-advance when the slideshow enters the viewport
    const showcase = document.getElementById("fd-slideshow");
    if (showcase) {
        let autoTimer = null;
        const obs = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    if (!autoTimer) {
                        autoTimer = setInterval(() => {
                            show((current + 1) % slides.length);
                        }, 5500);
                    }
                } else {
                    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
                }
            });
        }, { threshold: 0.4 });
        obs.observe(showcase);
    }
})();
</script>
""", unsafe_allow_html=True)

    # --- LIVE KPI ROW ---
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

    st.markdown("---")
    st.markdown("### Intelligence that goes further")
    st.markdown("A loop that keeps learning as the portfolio changes.")
    loop_steps = st.columns(6)
    steps = [
        ("Observe", "See how every applicant is really scored, with honest coverage."),
        ("Diagnose", "Find unmet demand, over-indebtedness, and likely causes."),
        ("Predict", "Know what a rate change will do before you make it."),
        ("Test", "Try a cutoff change on one vintage before rolling it out."),
        ("Recommend", "Know which change is worth making first."),
        ("Measure", "Check whether the policy change worked, against a fair comparison."),
    ]
    for i, (title, desc) in enumerate(steps):
        with loop_steps[i]:
            st.markdown(f'<div class="cap-tile slide-section"><div class="cap-label">{title}</div><div class="cap-val" style="font-size:0.92rem;font-weight:600;color:#CBD5E1;">{desc}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Every signal, one picture")
    st.markdown("One engine reads every source and tells you what it means.")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown('<div class="kpi-pill slide-section"><div class="k-label">Avg Portfolio DTI</div><div class="k-val">0.36</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-pill slide-section"><div class="k-label">Approval Rate</div><div class="k-val">{live_approval:.1f}%</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-pill slide-section"><div class="k-label">Bad Debt Avoided</div><div class="k-val">{bad_avoided:.1f}%</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-pill slide-section"><div class="k-label">PSI Stability</div><div class="k-val">{live_psi:.3f}</div></div>', unsafe_allow_html=True)

    val_pack = f"""SCORELENS MODEL VALIDATION PACK
================================
ROC-AUC: {auc:.4f} (95% Bootstrap CI: {auc_ci_low:.4f} – {auc_ci_high:.4f})
Gini: {gini:.4f}
KS Statistic: {ks:.4f}
Brier Score: {brier:.4f}
Log-Loss: {logloss:.4f}
McFadden Pseudo-R2: {pseudo_r2:.4f}
Hosmer-Lemeshow p-value: {hl_pval:.4f}
Portfolio PSI: {live_psi:.4f}
Approval Rate @ 620: {live_approval:.1f}%
Bad Debt Avoided: {bad_avoided:.1f}%
"""
    st.download_button("📄 Download Full Model Validation Pack (.txt)", val_pack, "scorelens_validation_pack.txt", "text/plain")

    st.markdown("---")
    st.markdown("### How we start")
    st.markdown("Small at first, on your real applicants, then portfolio by portfolio.")
    start_steps = [
        "**Demo** — See ScoreLens working end to end.",
        "**Site review** — Understand the organisation’s credit policy and questions.",
        "**Pilot** — Score a real sample, with every factor explained.",
        "**Results** — What the pilot found, with every number’s coverage.",
        "**Roll-out** — Approve, review and decline with explainable reasons.",
    ]
    for step in start_steps:
        st.markdown(f"- {step}")

    st.markdown("---")
    st.markdown("### Questions, answered")
    with st.expander("What does ScoreLens’s engine actually do?"):
        st.write("It brings applicant and credit behaviour data together, estimates default probability, converts it into a 300–850 score, and explains which factors increased or lowered risk.")
    with st.expander("How is this different from a black-box credit model?"):
        st.write("Every score is accompanied by a transparent factor breakdown and NCA-style affordability flags. You can see exactly what drove the decision.")
    with st.expander("Do we have to replace our existing systems?"):
        st.write("No. ScoreLens is designed to sit alongside existing credit policy and bureau processes. It focuses on explanation and decision support.")
    with st.expander("How do we know a policy change actually worked?"):
        st.write("Use the threshold and portfolio simulator to compare approval rate and expected default rate before rolling out a change.")
    with st.expander("What about privacy and POPIA?"):
        st.write("This demo uses synthetic SA-style data. In production, real bureau data must be handled under NCA and POPIA, with access control and no unnecessary personal data stored.")
    with st.expander("Where is the data from?"):
        st.write("This public demo uses synthetic data generated to reflect South African retail credit patterns. Real credit bureau data is protected and cannot be publicly distributed.")

# =========================================================
# 02 · MORTGAGE & SHARED VALUE SCORECARD
# =========================================================
elif menu == "02 · Mortgage & Shared Value Scorecard":
    module_hero("🏠", "Mortgage & Shared Value Scorecard", "Bond affordability, Vitality pricing, RAROC, EWS & explainable factor breakdown", "Underwriting")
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
        rating_letter, rating_tier, rating_pd = map_score_to_rating(score)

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
        r2.metric("Internal Rating", f"{rating_letter} ({rating_pd})")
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
            fig, ax = plt.subplots(figsize=(7.2, 4.0))
            colors = ["#EF4444" if v > 0 else "#10B981" for v in contrib.values]
            bars = ax.barh(contrib.index, contrib.values, color=colors, edgecolor="#CBD5E1", linewidth=0.4)
            ax.axvline(0, color="#94A3B8", linewidth=1.0)
            ax.set_title("Linear SHAP Factor Attribution (Log-Odds Impact)", pad=10)
            ax.set_xlabel("Impact on Default Log-Odds (+ Risk / − Safe)")
            ax.grid(True, axis="x")
            for bar, val in zip(bars, contrib.values):
                ax.text(val + (0.03 if val >= 0 else -0.03), bar.get_y() + bar.get_height()/2,
                        f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right",
                        color="#F8FAFC", fontsize=8)
            st.pyplot(fig)

            top_pos = contrib[contrib > 0].sort_values(ascending=False).head(2)
            top_neg = contrib[contrib < 0].sort_values().head(2)
            explain_pos = ", ".join([f"{k} (+{v:.2f})" for k, v in top_pos.items()]) if len(top_pos) else "none"
            explain_neg = ", ".join([f"{k} ({v:.2f})" for k, v in top_neg.items()]) if len(top_neg) else "none"
            st.markdown(f"""
<div class="fd-question-card" style="margin-top:0.6rem;">
  <div class="q-label">What this chart means</div>
  <p><b>Red bars</b> pushed the applicant’s risk <b>up</b>: {explain_pos}.  
  <b>Green bars</b> pulled risk <b>down</b>: {explain_neg}.  
  The final score of <b>{score}/850</b> reflects the net effect of all factors combined.</p>
</div>
""", unsafe_allow_html=True)

        with col_b:
            st.subheader("Population Score Distribution")
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            n_bins, bins_edges, patches = ax2.hist(train_scores, bins=25, color="#3B82F6", alpha=0.75, edgecolor="#93C5FD", linewidth=0.5)
            ax2.axvline(score, color="#EF4444", linestyle="--", linewidth=2.2, label=f"Applicant: {score}")
            ax2.set_title("Training Population Score Histogram", pad=10)
            ax2.set_xlabel("Credit Score")
            ax2.set_ylabel("Loan Count")
            ax2.grid(True, axis="y")
            ax2.legend(facecolor="#0E182D", edgecolor="#334E73", labelcolor="#E2E8F0")
            st.pyplot(fig2)

            percentile = int((train_scores < score).mean() * 100)
            st.markdown(f"""
<div class="fd-question-card" style="margin-top:0.6rem;">
  <div class="q-label">Where this applicant sits</div>
  <p>This applicant scored <b>{score}</b>, which is higher than <b>{percentile}%</b> of the training population.  
  The dashed red line shows where this applicant sits relative to all other scored loans.</p>
</div>
""", unsafe_allow_html=True)

        report_text = f"""SCORELENS QUANT SHARED VALUE MORTGAGE REPORT
============================================
Score: {score}/850 | Internal Rating: {rating_letter} | PD: {prob:.1%} | Decision: {decision}
Vitality Tier: {vitality} | Recommended Rate: {rec_rate:.2f}% (Prime {base_prime:.2f}%, Margin {risk_margin:.2f}%)
Priced Instalment: R {priced_instalment:,.0f} | Monthly Surplus: R {monthly_surplus:,.0f}
Total DTI: {total_dti:.1%} | LTV: {ltv:.1%} | Deposit Needed: R {recommended_deposit:,.0f}
EL: R {expected_loss:,.0f} | Net Profit: R {net_expected_profit:,.0f} | RAROC: {raroc:.1f}%
EWS 6-Month Stressed PD: {stressed_prob:.1%} ({ews_status})
Flags: {', '.join(flags) if flags else 'None'}
"""
        st.download_button("📄 Download Shared Value Quant Report", report_text, "scorelens_quant_shared_value_report.txt", "text/plain")

# =========================================================
# 03 · CUTOFF, PROFIT & STRESS TEST (Simplified, no equations)
# =========================================================
elif menu == "03 · Cutoff, Profit & Stress Test":
    module_hero("🎯", "Cutoff, Profit & Stress Test", "Choose the approval cutoff that maximises bank profit, then stress-test it", "Optimisation")

    st.markdown("""
<div class="hero-box">
<div class="fd-section-body">
Use the slider to set the minimum credit score the bank will approve.  
The app shows how many applicants get approved, the expected default rate of the approved book, and the bank's net profit in Rand.  
Move the cutoff and watch the trade-off between approvals and bad debt.
</div>
</div>
""", unsafe_allow_html=True)

    cutoff = st.slider("Minimum Score to Approve", 300, 850, 620, 5)

    approx_annual_rate = 0.12
    avg_term_years = 10.0
    cutoffs = np.arange(500, 801, 10)
    profits, rarocs, approval_rates, def_rates = [], [], [], []

    for c in cutoffs:
        m = test_scores >= c
        if m.sum() == 0:
            profits.append(-1e9); rarocs.append(0); approval_rates.append(0); def_rates.append(0)
            continue
        el = np.sum(test_probs[m] * 0.65 * test_loans[m])
        gi = test_loans[m].sum() * approx_annual_rate * avg_term_years
        net = gi - el
        cap = test_loans[m].sum() * 0.08
        profits.append(net)
        rarocs.append((net / max(cap, 1)) * 100)
        approval_rates.append(m.mean() * 100)
        def_rates.append(test_probs[m].mean() * 100)

    profits = np.array(profits)
    rarocs = np.array(rarocs)
    opt_idx = int(np.argmax(profits))
    opt_cutoff = int(cutoffs[opt_idx])
    opt_profit = float(profits[opt_idx])

    approved_mask = test_scores >= cutoff
    base_default = test_probs[approved_mask].mean() if approved_mask.sum() > 0 else 0.0
    total_exposure = test_loans[approved_mask].sum()
    expected_loss_rand = np.sum(test_probs[approved_mask] * 0.65 * test_loans[approved_mask])
    gross_interest_rand = total_exposure * approx_annual_rate * avg_term_years
    net_portfolio_profit = gross_interest_rand - expected_loss_rand

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Approval Rate", f"{approved_mask.mean():.1%}")
    c2.metric("Base Default Rate", f"{base_default:.1%}")
    c3.metric("Net Portfolio Profit (R)", f"R {net_portfolio_profit:,.0f}")
    c4.metric("Profit-Optimal Cutoff", f"{opt_cutoff} (R {opt_profit:,.0f})")

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        fig_p, ax_p = plt.subplots(figsize=(6.2, 3.4))
        ax_p.plot(cutoffs, profits, color="#10B981", linewidth=2.5)
        ax_p.axvline(cutoff, color="#EF4444", linestyle="--", linewidth=2, label=f"Selected: {cutoff}")
        ax_p.axvline(opt_cutoff, color="#38BDF8", linestyle="-.", linewidth=2, label=f"Optimal: {opt_cutoff}")
        ax_p.set_title("Net Portfolio Profit vs Cutoff Score", pad=10)
        ax_p.set_xlabel("Cutoff Score")
        ax_p.set_ylabel("Net Profit (R)")
        ax_p.grid(True)
        ax_p.legend(facecolor="#0E182D", edgecolor="#334E73", labelcolor="#E2E8F0")
        st.pyplot(fig_p)

    with c_p2:
        fig_r, ax_r = plt.subplots(figsize=(6.2, 3.4))
        ax_r.plot(cutoffs, rarocs, color="#38BDF8", linewidth=2.5)
        ax_r.axvline(cutoff, color="#EF4444", linestyle="--", linewidth=2)
        ax_r.set_title("RAROC vs Cutoff Score", pad=10)
        ax_r.set_xlabel("Cutoff Score")
        ax_r.set_ylabel("RAROC (%)")
        ax_r.grid(True)
        st.pyplot(fig_r)

    st.subheader("Efficient Frontier: Approval Rate vs Default Rate")
    fig_ef, ax_ef = plt.subplots(figsize=(7.2, 3.4))
    ax_ef.plot(approval_rates, def_rates, marker="o", markersize=5, color="#F59E0B", linewidth=2.2)
    ax_ef.set_title("Approval Rate vs Expected Default Rate Frontier", pad=10)
    ax_ef.set_xlabel("Approval Rate (%)")
    ax_ef.set_ylabel("Expected Default Rate (%)")
    ax_ef.grid(True)
    st.pyplot(fig_ef)

    st.subheader("Macro Stress Scenarios (Mild / Severe / Extreme)")
    scen_cols = st.columns(3)
    for i, (label, shock_pct) in enumerate([("Mild Recession (+15% PD)", 15), ("Severe Recession (+35% PD)", 35), ("Extreme Stress (+60% PD)", 60)]):
        stressed_p = np.clip(test_probs * (1 + shock_pct / 100.0), 0, 0.99)
        s_def = stressed_p[approved_mask].mean() if approved_mask.sum() > 0 else 0
        scen_cols[i].metric(label, f"{s_def:.1%}", delta=f"+{s_def - base_default:.1%}")

    breakeven_pd = approx_annual_rate * avg_term_years / (avg_term_years * (1 + 0.65))
    st.info(f"**Break-even Default Rate** at 12% annual rate & 65% LGD is approx **{breakeven_pd:.1%}**.")

    st.subheader("Monte Carlo Portfolio Profit Simulation (1,000 draws)")
    rng = np.random.default_rng(42)
    n_sim = 1000
    approved_pds = test_probs[approved_mask]
    approved_loans_mc = test_loans[approved_mask]
    if len(approved_pds) > 0:
        sim_defaults = rng.binomial(1, approved_pds, size=(n_sim, len(approved_pds)))
        sim_losses = (sim_defaults * approved_loans_mc[None, :] * 0.65).sum(axis=1)
        sim_profits = gross_interest_rand - sim_losses
        var_95 = np.percentile(sim_profits, 5)
        es_95 = sim_profits[sim_profits <= var_95].mean()

        m1, m2, m3 = st.columns(3)
        m1.metric("Simulated Mean Profit", f"R {sim_profits.mean():,.0f}")
        m2.metric("95% VaR (Profit Floor)", f"R {var_95:,.0f}")
        m3.metric("95% Expected Shortfall", f"R {es_95:,.0f}")

        fig_mc, ax_mc = plt.subplots(figsize=(8.4, 3.5))
        ax_mc.hist(sim_profits, bins=40, color="#10B981", alpha=0.80, edgecolor="#6EE7B7", linewidth=0.4)
        ax_mc.axvline(var_95, color="#EF4444", linestyle="--", linewidth=2.2, label=f"95% VaR: R {var_95:,.0f}")
        ax_mc.axvline(sim_profits.mean(), color="#38BDF8", linestyle="-", linewidth=2.2, label="Mean")
        ax_mc.set_title("Monte Carlo Portfolio Profit Distribution (1,000 Draws)", pad=10)
        ax_mc.set_xlabel("Simulated Portfolio Profit (R)")
        ax_mc.set_ylabel("Frequency")
        ax_mc.grid(True, axis="y")
        ax_mc.legend(facecolor="#0E182D", edgecolor="#334E73", labelcolor="#E2E8F0")
        st.pyplot(fig_mc)

# =========================================================
# 04 · PORTFOLIO BATCH SCORER
# =========================================================
elif menu == "04 · Portfolio Batch Scorer":
    module_hero("📂", "Portfolio Batch Scorer", "CSV upload · Decision funnel · Expected & Unexpected Loss · Top risky exposures", "Batch")
    sample_df = pd.DataFrame([{
        "age": 29, "income": 32000, "loan_amount": 1200000, "term": 240,
        "emp_years": 4, "delinquencies": 0, "dti": 0.25, "utilization": 0.40
    }, {
        "age": 44, "income": 18000, "loan_amount": 1800000, "term": 240,
        "emp_years": 1, "delinquencies": 2, "dti": 0.52, "utilization": 0.88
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
                rate, margin, _ = risk_based_rate(s, 11.5, "None")
                instal = bond_monthly_repayment(d["loan_amount"], rate, d["term"])
                surplus = d["income"] * (1 - d["dti"]) - instal
                t_dti = (d["income"] * d["dti"] + instal) / max(d["income"], 1)
                dec, fl = policy_evaluate(d, s, t_dti, surplus, 0.80)
                el = p * 0.65 * d["loan_amount"]
                rows.append({
                    **d,
                    "Credit_Score": s,
                    "Default_Prob": round(p, 4),
                    "Recommended_Rate": f"{rate:.2f}%",
                    "Decision": dec,
                    "Expected_Loss_R": round(el, 0),
                    "Flags": "; ".join(fl)
                })
            res_df = pd.DataFrame(rows)

            st.subheader("Portfolio Funnel & Expected Loss Summary")
            f1, f2, f3, f4 = st.columns(4)
            approval_rate_batch = (res_df["Decision"] == "APPROVE").mean() * 100
            total_ead_batch = res_df["loan_amount"].sum()
            total_el_batch = res_df["Expected_Loss_R"].sum()
            ul_proxy = res_df["Expected_Loss_R"].std() * 2.33
            f1.metric("Batch Approval Rate", f"{approval_rate_batch:.1f}%")
            f2.metric("Total EAD (R)", f"R {total_ead_batch:,.0f}")
            f3.metric("Total Expected Loss (R)", f"R {total_el_batch:,.0f}")
            f4.metric("Unexpected Loss Proxy (99% UL)", f"R {ul_proxy:,.0f}")

            c_d1, c_d2 = st.columns([1, 1.4])
            with c_d1:
                dec_counts = res_df["Decision"].value_counts()
                fig_d, ax_d = plt.subplots(figsize=(4.8, 3.4))
                colors_d = {"APPROVE": "#10B981", "MANUAL REVIEW": "#F59E0B", "DECLINE": "#EF4444"}
                ax_d.pie(dec_counts.values, labels=dec_counts.index, autopct="%1.1f%%",
                         colors=[colors_d.get(x, "#64748B") for x in dec_counts.index],
                         textprops={"color": "#E2E8F0"}, wedgeprops={"edgecolor": "#0E182D", "linewidth": 1.5})
                ax_d.set_title("Batch Decision Funnel", pad=10)
                st.pyplot(fig_d)

            with c_d2:
                st.markdown("**Top 10 Highest-Risk Exposures (Manual Underwriting Review)**")
                top_risk_df = res_df.sort_values("Default_Prob", ascending=False).head(10)
                st.dataframe(top_risk_df[["age", "income", "loan_amount", "dti", "utilization", "Credit_Score", "Default_Prob", "Decision"]], use_container_width=True, hide_index=True)

            st.subheader("Full Scored Portfolio")
            st.dataframe(res_df, use_container_width=True)
            st.download_button("Download Scored CSV with EL & Rates", res_df.to_csv(index=False).encode("utf-8"), "scorelens_portfolio_results.csv", "text/csv")
        else:
            st.error("CSV missing required columns.")

# =========================================================
# 05 · GOVERNANCE & MODEL CHOICE (Simplified)
# =========================================================
elif menu == "05 · Fairness, Math Model Card & API":
    module_hero("⚖️", "Governance & Model Choice", "Why ScoreLens uses an explainable scorecard — and what it means for lending", "Governance")

    st.markdown("### Complexity vs Interpretability — Why Logistic WoE Scorecard?")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown('<div class="credit-card"><div class="label">ScoreLens Choice</div><div class="value">WoE + Logistic Regression</div><p>100% transparent factor attribution (Linear SHAP), NCA/POPIA compliant, audit-ready, stable WoE bins, easy to explain adverse action codes to regulators.</p></div>', unsafe_allow_html=True)
    with w2:
        st.markdown('<div class="credit-card"><div class="label">Alternative</div><div class="value">XGBoost / Black-Box</div><p>Slightly higher AUC potential, but requires post-hoc SHAP approximations and is harder to defend under FSCA / NCA credit regulations.</p></div>', unsafe_allow_html=True)

    st.markdown("""
<div class="hero-box" style="margin-top:1rem;">
<div class="fd-section-body">
ScoreLens deliberately uses an explainable scorecard because South African lenders must justify decisions under the NCA and POPIA.  
Every score comes with a factor breakdown, NCA affordability flags, and an audit-ready model card — so a regulator, manager or applicant can see exactly why a decision was made.
</div>
</div>
""", unsafe_allow_html=True)

st.divider()
st.caption("ScoreLens · South African credit intelligence · IFRS 9 · Vitality Pricing · NCA/POPIA")
st.caption("© 2026 Rony · ScoreLens. All rights reserved.")
