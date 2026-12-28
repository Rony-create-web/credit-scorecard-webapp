# ScoreLens — Explainable Credit Risk Scorecard

**Live Demo:** [your-app-url.streamlit.app](https://your-app-url.streamlit.app)

## Overview
ScoreLens is an interactive credit risk scorecard web application built with Weight of Evidence (WoE) binning and Logistic Regression. It estimates probability of default (PD), converts it into a 300–850 credit score, and shows a transparent factor breakdown explaining which applicant features increase or decrease risk.

## Features
- Real-time Probability of Default (PD) estimation
- Credit score scaling (300–850)
- Factor breakdown chart (red = higher risk, green = lower risk)
- End-to-end pipeline: synthetic SA-style data → WoE binning → Logistic Regression → linear SHAP-equivalent contributions

## Tech Stack
Python, scikit-learn, Streamlit, Pandas, NumPy, Matplotlib

## Model Details
- **Model**: Logistic Regression on WoE-encoded features
- **Evaluation**: ROC-AUC on a held-out 20% test set
- **Explainability**: Linear SHAP equivalent (`coef × (x − mean)`)

## Limitations
- Uses synthetic data modelled on South African retail credit profiles
- Real SA credit bureau data is protected under NCA and POPIA and cannot be publicly distributed
- Score scaling parameters are illustrative and require calibration on production data
