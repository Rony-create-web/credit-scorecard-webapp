# Credit Default Scorecard Web App

**Live Demo:** [your-app-url.streamlit.app](https://your-app-url.streamlit.app)

## Overview
An explainable credit risk scorecard built with WoE (Weight of Evidence) binning and Logistic Regression, deployed as an interactive Streamlit web application.

## Features
- Real-time probability of default (PD) estimation
- Credit score scaling (300–850)
- Factor breakdown showing which features increase/decrease risk
- Full pipeline automated: synthetic data generation → WoE binning → Logistic Regression → factor contribution analysis

## Tech Stack
Python, scikit-learn, Streamlit, Pandas, NumPy, Matplotlib

## Model Details
- **Approach**: Logistic Regression on WoE-encoded features
- **Evaluation**: ROC-AUC on a held-out 20% test set
- **Explainability**: Linear SHAP equivalent (`coef × (x − mean)`) displayed per applicant

## Limitations
- Uses synthetic data for demonstration; not trained on real South African credit bureau data
- Score scaling parameters are illustrative
