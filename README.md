# 🏦 Dubai Digital Banking Adoption — Analytics Dashboard

An interactive Streamlit dashboard analysing what drives Dubai residents to switch from traditional banks (ENBD, ADCB, FAB) to digital-first banks (Liv, Mashreq Neo, Wio, YAP).

## 📊 Features

- **Exploratory Data Analysis** — Interactive sunburst charts, heatmaps, violin plots, radar charts, and drill-down cross-analysis across demographics, digital readiness, drivers, and barriers
- **Classification** — Decision Tree, Random Forest, Logistic Regression, XGBoost predicting banking preference (Traditional/Digital/Both) with confusion matrices, ROC curves, and feature importance
- **Clustering** — K-Means and Hierarchical clustering with Elbow/Silhouette optimisation, PCA and t-SNE visualisation, and named persona profiles
- **Association Rule Mining** — Apriori algorithm discovering co-occurrence patterns with interactive rule explorer, support/confidence/lift scatter, and network graphs
- **Regression** — Linear, Ridge, Lasso, Random Forest regressors predicting satisfaction and digital transaction frequency with residual analysis
- **Prescriptive Insights** — Data-driven recommendations and targeting matrix

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🌐 Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file path: `app.py`
5. Deploy

## 📁 Project Structure

```
├── app.py                          # Main Streamlit application
├── dubai_banking_survey_data.csv   # Survey dataset (2,000 respondents)
├── requirements.txt                # Python dependencies
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
└── README.md
```

## 📋 Dataset

- **2,000 respondents** from Dubai (UAE Nationals + Expats)
- **25 questions** across 7 sections (all 5-point Likert/ordinal scales)
- **Sections:** Demographics, Banking Behaviour, Digital Readiness, Adoption Drivers, Barriers & Trust, Social Influence, Adoption Intent

## 🛠️ Tech Stack

- Streamlit · Plotly · Pandas · NumPy
- Scikit-Learn · XGBoost · MLxtend · SciPy
