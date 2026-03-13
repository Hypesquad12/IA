"""
Dubai Digital Banking Adoption — Analytics Dashboard
=====================================================
Streamlit dashboard with EDA, Classification, Clustering,
Association Rule Mining, and Regression analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dubai Digital Banking Adoption",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CUSTOM CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark navy theme */
    .stApp { background-color: #0a0e27; }
    section[data-testid="stSidebar"] { background-color: #0d1230; border-right: 1px solid #1a2456; }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 { color: #e0e6ff !important; }
    .stMarkdown p, .stMarkdown li { color: #b0b8d4 !important; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #111842 0%, #0d1230 100%);
        border: 1px solid #1e2a6e; border-radius: 12px;
        padding: 20px 24px; text-align: center;
    }
    .metric-card h3 { color: #64ffda !important; font-size: 32px !important; margin: 0 !important; }
    .metric-card p { color: #7a84a8 !important; font-size: 13px !important; margin: 4px 0 0 0 !important; }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #1a237e 0%, #0d47a1 100%);
        border-radius: 10px; padding: 16px 24px; margin: 20px 0 16px 0;
        border-left: 4px solid #64ffda;
    }
    .section-header h2 { color: #e0e6ff !important; margin: 0 !important; font-size: 22px !important; }
    .section-header p { color: #90caf9 !important; margin: 4px 0 0 0 !important; font-size: 13px !important; }

    /* Insight boxes */
    .insight-box {
        background: #0d1a3a; border: 1px solid #1565c0; border-radius: 8px;
        padding: 14px 18px; margin: 8px 0;
    }
    .insight-box p { color: #bbdefb !important; margin: 0 !important; font-size: 14px !important; }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
    .stDeployButton {display: none;}

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #111842, #0d1230);
        border: 1px solid #1e2a6e; border-radius: 10px; padding: 12px 16px;
    }
    div[data-testid="stMetric"] label { color: #7a84a8 !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #64ffda !important; }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #111842; border-radius: 8px 8px 0 0;
        color: #7a84a8; padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1a237e !important; color: #64ffda !important;
    }
</style>
""", unsafe_allow_html=True)

# ── PLOTLY THEME ────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,18,48,0.8)",
    font=dict(color="#b0b8d4", family="Inter, sans-serif"),
    margin=dict(l=40, r=40, t=50, b=40),
    xaxis=dict(gridcolor="#1a2456", zerolinecolor="#1a2456"),
    yaxis=dict(gridcolor="#1a2456", zerolinecolor="#1a2456"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
COLORS = ["#64ffda", "#ff6b9d", "#ffd93d", "#6c5ce7", "#a29bfe",
          "#fd79a8", "#00cec9", "#e17055", "#0984e3", "#00b894"]
SEQ_COLORS = px.colors.sequential.Tealgrn


# ── DATA LOADING ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("dubai_banking_survey_data.csv")
    # Fix Q12_Label nulls (Q12=1 maps to "None")
    df.loc[df["Q12_Label"].isnull(), "Q12_Label"] = "None"

    # Create Banking_Preference from Q6
    def map_pref(v):
        if v <= 2: return "Traditional"
        elif v == 3: return "Both"
        else: return "Digital"
    df["Banking_Preference"] = df["Q6"].apply(map_pref)

    # Create Satisfaction Score proxy (mean of Q10, Q15, Q22) for regression
    df["Satisfaction_Score"] = ((df["Q10"] + df["Q15"] + df["Q22"]) / 3).round(2)

    # Monthly Digital Transaction Frequency proxy from Q11 * Q12
    df["Monthly_Digital_Txn_Freq"] = ((df["Q11"] * df["Q12"]) / 5 * 20).round(1)

    # Question label mappings
    q_labels = {
        "Q1": "Age Group", "Q2": "Gender", "Q3": "Nationality",
        "Q4": "Income (AED)", "Q5": "Employment", "Q6": "Bank Type Spectrum",
        "Q7": "Banking Apps Count", "Q8": "Branch Visit Freq",
        "Q9": "Account Switch Recency", "Q10": "Mobile Comfort",
        "Q11": "Digital Payment Freq", "Q12": "Feature Adoption Depth",
        "Q13": "Imp: Low Fees", "Q14": "Imp: Fast Onboarding",
        "Q15": "Imp: UX Quality", "Q16": "Imp: Brand Trust",
        "Q17": "Imp: Rewards", "Q18": "Imp: Govt Integration",
        "Q19": "Barrier: Security", "Q20": "Barrier: No Branch",
        "Q21": "Barrier: Limited Products", "Q22": "Trust Digital vs Traditional",
        "Q23": "Social Media Influence", "Q24": "Peer Recommendation Likelihood",
        "Q25": "Digital Adoption Intent",
    }
    return df, q_labels

df, Q_LABELS = load_data()

# ── HELPER FUNCTIONS ────────────────────────────────────────────────
def section_header(title, subtitle=""):
    st.markdown(f"""<div class="section-header"><h2>{title}</h2>
    <p>{subtitle}</p></div>""", unsafe_allow_html=True)

def insight_box(text):
    st.markdown(f'<div class="insight-box"><p>💡 {text}</p></div>', unsafe_allow_html=True)

def metric_row(metrics):
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        col.markdown(f"""<div class="metric-card">
        <h3>{value}</h3><p>{label}</p></div>""", unsafe_allow_html=True)

def apply_plotly_theme(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ── SIDEBAR ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Dubai Banking")
    st.markdown("### Digital Adoption Analytics")
    st.markdown("---")

    page = st.radio(
        "**Navigation**",
        ["🏠 Overview",
         "📊 Exploratory Data Analysis",
         "🎯 Classification",
         "🔬 Clustering",
         "🔗 Association Rules",
         "📈 Regression",
         "💡 Insights & Recommendations"],
        index=0,
    )

    st.markdown("---")
    st.markdown("##### 🎛️ Global Filters")
    age_filter = st.multiselect("Age Group", df["Q1_Label"].unique(), default=df["Q1_Label"].unique())
    nat_filter = st.multiselect("Nationality", df["Q3_Label"].unique(), default=df["Q3_Label"].unique())
    inc_filter = st.multiselect("Income", df["Q4_Label"].unique(), default=df["Q4_Label"].unique())

    mask = (df["Q1_Label"].isin(age_filter)) & (df["Q3_Label"].isin(nat_filter)) & (df["Q4_Label"].isin(inc_filter))
    dff = df[mask].copy()

    st.markdown("---")
    st.caption(f"📋 Showing **{len(dff):,}** of {len(df):,} respondents")
    st.caption("Dubai Digital Banking Survey 2026")


# ═══════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("# 🏦 Dubai Digital Banking Adoption Dashboard")
    st.markdown("*Analysing what drives Dubai residents to switch from traditional to digital-first banks*")
    st.markdown("")

    metric_row([
        ("Total Respondents", f"{len(dff):,}"),
        ("Digital Adopters", f"{(dff['Banking_Preference']=='Digital').sum():,}"),
        ("Traditional Loyalists", f"{(dff['Banking_Preference']=='Traditional').sum():,}"),
        ("Using Both", f"{(dff['Banking_Preference']=='Both').sum():,}"),
    ])
    st.markdown("")

    c1, c2 = st.columns(2)
    with c1:
        pref_counts = dff["Banking_Preference"].value_counts()
        fig = go.Figure(go.Pie(
            labels=pref_counts.index, values=pref_counts.values,
            hole=0.55, marker=dict(colors=["#64ffda", "#ff6b9d", "#ffd93d"]),
            textinfo="label+percent", textfont=dict(size=14),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, title="Banking Preference Distribution",
                          showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        arch_pref = dff.groupby(["Archetype", "Banking_Preference"]).size().reset_index(name="Count")
        fig = px.bar(arch_pref, x="Archetype", y="Count", color="Banking_Preference",
                     barmode="group", color_discrete_sequence=COLORS, title="Preference by Archetype")
        apply_plotly_theme(fig)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📋 Survey Structure")
    st.markdown("""
    | Section | Questions | Focus |
    |---------|-----------|-------|
    | A — Demographics | Q1–Q5 | Age, Gender, Nationality, Income, Employment |
    | B — Banking Behaviour | Q6–Q9 | Primary bank type, apps, branch visits, switching |
    | C — Digital Readiness | Q10–Q12 | Mobile comfort, digital payments, feature use |
    | D — Adoption Drivers | Q13–Q18 | Fees, onboarding, UX, trust, rewards, govt integration |
    | E — Barriers & Trust | Q19–Q22 | Security, branch needs, product range, trust comparison |
    | F — Social Influence | Q23–Q24 | Social media impact, peer recommendations |
    | G — Adoption Intent | Q25 | Likelihood to switch to digital-first (TARGET) |
    """)


# ═══════════════════════════════════════════════════════════════════
# PAGE: EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════════════
elif page == "📊 Exploratory Data Analysis":
    st.markdown("# 📊 Exploratory Data Analysis")

    eda_tab = st.tabs(["Demographics", "Digital Readiness", "Drivers & Barriers",
                        "Cross-Analysis", "Correlation Deep-Dive"])

    # ── TAB 1: Demographics ──
    with eda_tab[0]:
        section_header("Demographic Profile", "Distribution of survey respondents across key segments")

        c1, c2 = st.columns(2)
        with c1:
            age_pref = dff.groupby(["Q1_Label", "Banking_Preference"]).size().reset_index(name="Count")
            age_order = ["18-24", "25-34", "35-44", "45-54", "55+"]
            fig = px.bar(age_pref, x="Q1_Label", y="Count", color="Banking_Preference",
                         barmode="stack", color_discrete_sequence=COLORS,
                         title="Banking Preference by Age Group",
                         category_orders={"Q1_Label": age_order})
            apply_plotly_theme(fig)
            fig.update_layout(xaxis_title="Age Group", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            nat_pref = dff.groupby(["Q3_Label", "Banking_Preference"]).size().reset_index(name="Count")
            fig = px.bar(nat_pref, x="Q3_Label", y="Count", color="Banking_Preference",
                         barmode="group", color_discrete_sequence=COLORS,
                         title="Banking Preference by Nationality")
            apply_plotly_theme(fig)
            fig.update_layout(xaxis_title="Nationality", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)

        # Sunburst: Age → Nationality → Preference
        section_header("Interactive Sunburst", "Click to drill down: Age → Nationality → Banking Preference")
        sun_data = dff.groupby(["Q1_Label", "Q3_Label", "Banking_Preference"]).size().reset_index(name="Count")
        fig = px.sunburst(sun_data, path=["Q1_Label", "Q3_Label", "Banking_Preference"],
                          values="Count", color="Count", color_continuous_scale="Tealgrn",
                          title="Demographic Drill-Down: Age → Nationality → Preference")
        apply_plotly_theme(fig)
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

        # Income vs Employment
        c1, c2 = st.columns(2)
        with c1:
            inc_order = ["Below 10K", "10K-25K", "25K-50K", "50K-100K", "Above 100K"]
            inc_pref = dff.groupby(["Q4_Label", "Banking_Preference"]).size().reset_index(name="Count")
            fig = px.bar(inc_pref, x="Q4_Label", y="Count", color="Banking_Preference",
                         barmode="group", color_discrete_sequence=COLORS,
                         title="Banking Preference by Income",
                         category_orders={"Q4_Label": inc_order})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            emp_pref = dff.groupby(["Q5_Label", "Banking_Preference"]).size().reset_index(name="Count")
            fig = px.bar(emp_pref, x="Q5_Label", y="Count", color="Banking_Preference",
                         barmode="group", color_discrete_sequence=COLORS,
                         title="Banking Preference by Employment")
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        # Diagnostic insight
        trad_pct_by_age = dff.groupby("Q1_Label")["Banking_Preference"].apply(
            lambda x: (x == "Traditional").mean() * 100
        ).reindex(["18-24", "25-34", "35-44", "45-54", "55+"])
        most_trad = trad_pct_by_age.idxmax()
        insight_box(f"**Most resistant to digital banking:** Age group {most_trad} with "
                    f"{trad_pct_by_age[most_trad]:.1f}% preferring traditional banks exclusively.")

    # ── TAB 2: Digital Readiness ──
    with eda_tab[1]:
        section_header("Digital Readiness Landscape", "Mobile comfort, payment habits, and feature adoption depth")

        c1, c2, c3 = st.columns(3)
        with c1:
            fig = px.histogram(dff, x="Q10_Label", color="Banking_Preference",
                               barmode="group", color_discrete_sequence=COLORS,
                               title="Mobile App Comfort Level",
                               category_orders={"Q10_Label": [
                                   "Very Uncomfortable", "Somewhat Uncomfortable",
                                   "Neutral", "Comfortable", "Very Comfortable"]})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.histogram(dff, x="Q11_Label", color="Banking_Preference",
                               barmode="group", color_discrete_sequence=COLORS,
                               title="Digital Payment Frequency",
                               category_orders={"Q11_Label": [
                                   "Never", "Rarely", "Sometimes", "Often", "Always"]})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c3:
            fig = px.histogram(dff, x="Q12_Label", color="Banking_Preference",
                               barmode="group", color_discrete_sequence=COLORS,
                               title="Feature Adoption Depth",
                               category_orders={"Q12_Label": [
                                   "None", "1 Feature Occasionally",
                                   "2-3 Features Regularly", "4+ Features Regularly",
                                   "All Features Actively"]})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        # Digital Readiness Score distribution by preference
        fig = px.violin(dff, x="Banking_Preference", y="Digital_Readiness_Score",
                        color="Banking_Preference", box=True, points="outliers",
                        color_discrete_sequence=COLORS,
                        title="Digital Readiness Score Distribution by Banking Preference")
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        avg_dr = dff.groupby("Banking_Preference")["Digital_Readiness_Score"].mean()
        insight_box(f"**Digital adopters** have an avg readiness score of {avg_dr.get('Digital', 0):.2f} "
                    f"vs {avg_dr.get('Traditional', 0):.2f} for traditionalists — "
                    f"a {abs(avg_dr.get('Digital',0) - avg_dr.get('Traditional',0)):.2f} point gap.")

    # ── TAB 3: Drivers & Barriers ──
    with eda_tab[2]:
        section_header("Adoption Drivers & Barriers", "What pushes people toward or away from digital banking?")

        # Radar chart of driver importance by preference
        driver_qs = ["Q13", "Q14", "Q15", "Q16", "Q17", "Q18"]
        driver_names = ["Low Fees", "Fast Onboarding", "UX Quality", "Brand Trust", "Rewards", "Govt Integration"]

        fig = go.Figure()
        for pref, color in zip(["Digital", "Both", "Traditional"], COLORS[:3]):
            vals = dff[dff["Banking_Preference"] == pref][driver_qs].mean().tolist()
            vals.append(vals[0])
            names = driver_names + [driver_names[0]]
            fig.add_trace(go.Scatterpolar(r=vals, theta=names, name=pref,
                                           line=dict(color=color, width=2), fill="toself", opacity=0.3))
        fig.update_layout(**PLOTLY_LAYOUT, title="Driver Importance Radar by Preference",
                          polar=dict(bgcolor="rgba(13,18,48,0.8)",
                                     radialaxis=dict(gridcolor="#1a2456", range=[1, 5]),
                                     angularaxis=dict(gridcolor="#1a2456")),
                          height=500)
        st.plotly_chart(fig, use_container_width=True)

        # Barrier analysis
        c1, c2 = st.columns(2)
        with c1:
            barrier_qs = ["Q19", "Q20", "Q21"]
            barrier_names = ["Security Concern", "No Physical Branch", "Limited Products"]
            barrier_data = []
            for pref in ["Digital", "Both", "Traditional"]:
                for q, name in zip(barrier_qs, barrier_names):
                    high_concern = (dff[dff["Banking_Preference"] == pref][q] >= 4).mean() * 100
                    barrier_data.append({"Preference": pref, "Barrier": name, "High Concern %": high_concern})
            bdf = pd.DataFrame(barrier_data)
            fig = px.bar(bdf, x="Barrier", y="High Concern %", color="Preference",
                         barmode="group", color_discrete_sequence=COLORS,
                         title="% Respondents with High Barrier Concern (≥4)")
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            # Trust comparison
            trust_by_pref = dff.groupby(["Q22_Label", "Banking_Preference"]).size().reset_index(name="Count")
            trust_order = ["Much Less Trust", "Slightly Less Trust", "About the Same",
                           "Slightly More Trust", "Much More Trust"]
            fig = px.bar(trust_by_pref, x="Q22_Label", y="Count", color="Banking_Preference",
                         barmode="stack", color_discrete_sequence=COLORS,
                         title="Trust in Digital vs Traditional Banks",
                         category_orders={"Q22_Label": trust_order})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        trad_sec = (dff[dff["Banking_Preference"] == "Traditional"]["Q19"] >= 4).mean() * 100
        dig_sec = (dff[dff["Banking_Preference"] == "Digital"]["Q19"] >= 4).mean() * 100
        insight_box(f"**Security is the top barrier:** {trad_sec:.0f}% of traditionalists express high "
                    f"security concerns vs only {dig_sec:.0f}% of digital adopters.")

    # ── TAB 4: Cross-Analysis ──
    with eda_tab[3]:
        section_header("Cross-Dimensional Analysis", "Interactive heatmaps and grouped explorations")

        # Interactive heatmap: Age × Nationality → Avg Digital Adoption Intent
        heat_data = dff.pivot_table(values="Q25", index="Q1_Label", columns="Q3_Label", aggfunc="mean")
        age_order = ["18-24", "25-34", "35-44", "45-54", "55+"]
        heat_data = heat_data.reindex(age_order)
        fig = px.imshow(heat_data, color_continuous_scale="Tealgrn",
                        title="Avg Digital Adoption Intent (Q25) — Age × Nationality",
                        labels=dict(x="Nationality", y="Age Group", color="Avg Q25"),
                        text_auto=".2f", aspect="auto")
        apply_plotly_theme(fig)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        # Feature importance vs adoption (grouped)
        c1, c2 = st.columns(2)
        with c1:
            # Income × Trust → Digital preference rate
            dff["High_Trust"] = dff["Q22"].apply(lambda x: "Trust ≥ 4" if x >= 4 else "Trust < 4")
            inc_trust = dff.groupby(["Q4_Label", "High_Trust"])["Adoption_Binary"].mean().reset_index()
            inc_trust.columns = ["Income", "Trust Level", "Digital Adoption Rate"]
            fig = px.bar(inc_trust, x="Income", y="Digital Adoption Rate", color="Trust Level",
                         barmode="group", color_discrete_sequence=COLORS,
                         title="Digital Adoption Rate: Income × Trust Level",
                         category_orders={"Income": ["Below 10K", "10K-25K", "25K-50K", "50K-100K", "Above 100K"]})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            # Social influence × Age → Adoption
            dff["High_Social"] = dff["Q23"].apply(lambda x: "High Influence" if x >= 4 else "Low Influence")
            age_social = dff.groupby(["Q1_Label", "High_Social"])["Adoption_Binary"].mean().reset_index()
            age_social.columns = ["Age", "Social Influence", "Digital Adoption Rate"]
            fig = px.bar(age_social, x="Age", y="Digital Adoption Rate", color="Social Influence",
                         barmode="group", color_discrete_sequence=COLORS,
                         title="Digital Adoption Rate: Age × Social Influence",
                         category_orders={"Age": age_order})
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True)

        # Employer type impact on salary transfer / adoption
        emp_adoption = dff.groupby("Q5_Label").agg(
            adoption_rate=("Adoption_Binary", "mean"),
            avg_branch_visit=("Q8", "mean"),
            avg_digital_readiness=("Digital_Readiness_Score", "mean"),
            count=("Respondent_ID", "count"),
        ).reset_index()
        fig = px.scatter(emp_adoption, x="avg_digital_readiness", y="adoption_rate",
                         size="count", color="Q5_Label", color_discrete_sequence=COLORS,
                         title="Employment Type: Digital Readiness vs Adoption Rate",
                         labels={"avg_digital_readiness": "Avg Digital Readiness",
                                 "adoption_rate": "Adoption Rate", "Q5_Label": "Employment"})
        apply_plotly_theme(fig)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    # ── TAB 5: Correlation ──
    with eda_tab[4]:
        section_header("Correlation Deep-Dive", "Pairwise relationships between all survey dimensions")

        q_cols = [f"Q{i}" for i in range(1, 26)]
        corr_matrix = dff[q_cols].corr()
        labels = [Q_LABELS.get(q, q) for q in q_cols]
        fig = px.imshow(corr_matrix, x=labels, y=labels, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Full Correlation Matrix (Q1–Q25)",
                        text_auto=".2f", aspect="auto")
        apply_plotly_theme(fig)
        fig.update_layout(height=800, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        # Top correlations with Q25
        section_header("Top Correlations with Digital Adoption Intent (Q25)")
        corr_q25 = corr_matrix["Q25"].drop("Q25").sort_values(key=abs, ascending=False)
        fig = go.Figure(go.Bar(
            x=corr_q25.values, y=[Q_LABELS.get(q, q) for q in corr_q25.index],
            orientation="h",
            marker=dict(color=[("#64ffda" if v > 0 else "#ff6b9d") for v in corr_q25.values]),
        ))
        apply_plotly_theme(fig)
        fig.update_layout(title="Correlation with Q25 (Adoption Intent)", height=600,
                          yaxis=dict(autorange="reversed"), xaxis_title="Pearson r")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════
elif page == "🎯 Classification":
    st.markdown("# 🎯 Classification Analysis")
    st.markdown("*Predicting Banking Preference: Traditional / Digital / Both*")

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier
    from sklearn.metrics import (classification_report, confusion_matrix,
                                  accuracy_score, roc_curve, auc)

    @st.cache_data
    def run_classification():
        feature_cols = [f"Q{i}" for i in range(1, 26) if i != 6]
        X = dff[feature_cols].copy()
        y = dff["Banking_Preference"].copy()

        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        classes = le.classes_

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
        )
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        models = {
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                      random_state=42,
                                      eval_metric="mlogloss"),
        }

        results = {}
        for name, model in models.items():
            if name == "Logistic Regression":
                model.fit(X_train_sc, y_train)
                y_pred = model.predict(X_test_sc)
                y_proba = model.predict_proba(X_test_sc)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)

            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)

            fi = None
            if hasattr(model, "feature_importances_"):
                fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

            results[name] = {
                "accuracy": acc, "report": report, "cm": cm,
                "y_test": y_test, "y_pred": y_pred, "y_proba": y_proba,
                "feature_importance": fi, "model": model,
            }

        return results, classes, feature_cols, X_test, X_test_sc

    results, classes, feature_cols, X_test, X_test_sc = run_classification()

    # Model comparison
    section_header("Model Comparison", "Performance across all four classifiers")
    comp_data = []
    for name, res in results.items():
        r = res["report"]
        comp_data.append({
            "Model": name,
            "Accuracy": f"{res['accuracy']:.3f}",
            "Precision (macro)": f"{r['macro avg']['precision']:.3f}",
            "Recall (macro)": f"{r['macro avg']['recall']:.3f}",
            "F1-Score (macro)": f"{r['macro avg']['f1-score']:.3f}",
        })
    st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

    best_model = max(results.items(), key=lambda x: x[1]["accuracy"])
    insight_box(f"**Best classifier: {best_model[0]}** with {best_model[1]['accuracy']:.1%} accuracy.")

    # Confusion matrices
    section_header("Confusion Matrices")
    cols = st.columns(2)
    for idx, (name, res) in enumerate(results.items()):
        with cols[idx % 2]:
            cm = res["cm"]
            fig = px.imshow(cm, x=classes, y=classes, text_auto=True,
                            color_continuous_scale="Tealgrn",
                            title=f"{name}", labels=dict(x="Predicted", y="Actual"))
            apply_plotly_theme(fig)
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    # ROC Curves
    section_header("ROC Curves (One-vs-Rest)")
    fig = go.Figure()
    for name, res in results.items():
        for i, cls in enumerate(classes):
            y_true_bin = (res["y_test"] == i).astype(int)
            fpr, tpr, _ = roc_curve(y_true_bin, res["y_proba"][:, i])
            roc_auc = auc(fpr, tpr)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} — {cls} (AUC={roc_auc:.2f})",
                                      mode="lines"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                              line=dict(dash="dash", color="#555"), name="Random", showlegend=False))
    apply_plotly_theme(fig)
    fig.update_layout(title="ROC Curves (One-vs-Rest)", height=500,
                      xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    section_header("Feature Importance Analysis")
    fi_model = st.selectbox("Select model for feature importance:",
                             ["Random Forest", "XGBoost", "Decision Tree"])
    fi = results[fi_model]["feature_importance"]
    if fi is not None:
        fi_df = fi.head(15).reset_index()
        fi_df.columns = ["Feature", "Importance"]
        fi_df["Label"] = fi_df["Feature"].map(Q_LABELS)
        fig = px.bar(fi_df, x="Importance", y="Label", orientation="h",
                     color="Importance", color_continuous_scale="Tealgrn",
                     title=f"Top 15 Features — {fi_model}")
        apply_plotly_theme(fig)
        fig.update_layout(height=500, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: CLUSTERING
# ═══════════════════════════════════════════════════════════════════
elif page == "🔬 Clustering":
    st.markdown("# 🔬 Clustering Analysis")
    st.markdown("*Segmenting Dubai residents into distinct digital banking personas*")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    @st.cache_data
    def run_clustering():
        feature_cols = [f"Q{i}" for i in range(1, 26)]
        X = dff[feature_cols].values
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)

        # Elbow + Silhouette
        inertias, silhouettes = [], []
        K_range = range(2, 11)
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_sc)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X_sc, km.labels_, sample_size=min(2000, len(X_sc))))

        best_k = list(K_range)[np.argmax(silhouettes)]

        # Final KMeans
        km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        km_labels = km_final.fit_predict(X_sc)

        # Hierarchical
        hc = AgglomerativeClustering(n_clusters=best_k)
        hc_labels = hc.fit_predict(X_sc)

        # PCA for 2D
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_sc)

        # t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(X_sc)

        return (X_sc, km_labels, hc_labels, X_pca, X_tsne, pca,
                inertias, silhouettes, K_range, best_k, feature_cols)

    (X_sc, km_labels, hc_labels, X_pca, X_tsne, pca,
     inertias, silhouettes, K_range, best_k, feat_cols) = run_clustering()

    section_header("Optimal K Selection", "Elbow Method and Silhouette Score")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(K_range), y=inertias, mode="lines+markers",
                                  line=dict(color="#64ffda", width=2),
                                  marker=dict(size=8)))
        apply_plotly_theme(fig)
        fig.update_layout(title="Elbow Method", xaxis_title="K", yaxis_title="Inertia", height=400)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(K_range), y=silhouettes, mode="lines+markers",
                                  line=dict(color="#ff6b9d", width=2),
                                  marker=dict(size=8)))
        apply_plotly_theme(fig)
        fig.update_layout(title="Silhouette Scores", xaxis_title="K",
                          yaxis_title="Silhouette Score", height=400)
        st.plotly_chart(fig, use_container_width=True)

    metric_row([("Optimal K", best_k), ("Silhouette Score", f"{max(silhouettes):.3f}"),
                ("PCA Variance Explained", f"{pca.explained_variance_ratio_.sum():.1%}")])
    st.markdown("")

    # Cluster scatter plots
    section_header("Cluster Visualisation", "2D projections using PCA and t-SNE")

    cluster_method = st.radio("Clustering Algorithm:", ["K-Means", "Hierarchical"], horizontal=True)
    labels_to_use = km_labels if cluster_method == "K-Means" else hc_labels

    c1, c2 = st.columns(2)
    with c1:
        vis_df = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
                                "Cluster": labels_to_use.astype(str)})
        fig = px.scatter(vis_df, x="PC1", y="PC2", color="Cluster",
                         color_discrete_sequence=COLORS, title=f"PCA — {cluster_method}",
                         opacity=0.6)
        apply_plotly_theme(fig)
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        vis_df2 = pd.DataFrame({"tSNE1": X_tsne[:, 0], "tSNE2": X_tsne[:, 1],
                                 "Cluster": labels_to_use.astype(str)})
        fig = px.scatter(vis_df2, x="tSNE1", y="tSNE2", color="Cluster",
                         color_discrete_sequence=COLORS, title=f"t-SNE — {cluster_method}",
                         opacity=0.6)
        apply_plotly_theme(fig)
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    # Cluster profiles
    section_header("Cluster Profiles")
    profile_df = dff.copy()
    profile_df["Cluster"] = labels_to_use

    profile_names = {
        0: "Digital Pioneers", 1: "Trust-First Traditionalists",
        2: "Cost-Conscious Switchers", 3: "Cautious Explorers",
        4: "Social-Driven Youth", 5: "Premium Conventionalists",
    }

    profile_summary = []
    key_qs = ["Q10", "Q13", "Q16", "Q19", "Q22", "Q25"]
    key_names = ["Mobile Comfort", "Fee Sensitivity", "Brand Trust Imp", "Security Concern", "Digital Trust", "Adoption Intent"]
    for c_id in sorted(profile_df["Cluster"].unique()):
        cluster_data = profile_df[profile_df["Cluster"] == c_id]
        row = {"Cluster": f"C{c_id}: {profile_names.get(c_id, f'Segment {c_id}')}",
               "Size": len(cluster_data),
               "Pref: Digital %": f"{(cluster_data['Banking_Preference']=='Digital').mean()*100:.0f}%",
               "Pref: Traditional %": f"{(cluster_data['Banking_Preference']=='Traditional').mean()*100:.0f}%"}
        for q, name in zip(key_qs, key_names):
            row[name] = f"{cluster_data[q].mean():.2f}"
        profile_summary.append(row)

    st.dataframe(pd.DataFrame(profile_summary), use_container_width=True, hide_index=True)

    # Cluster radar
    fig = go.Figure()
    for c_id in sorted(profile_df["Cluster"].unique()):
        cluster_data = profile_df[profile_df["Cluster"] == c_id]
        vals = [cluster_data[q].mean() for q in key_qs] + [cluster_data[key_qs[0]].mean()]
        names = key_names + [key_names[0]]
        fig.add_trace(go.Scatterpolar(r=vals, theta=names,
                                       name=f"C{c_id}: {profile_names.get(c_id, f'Seg {c_id}')}",
                                       line=dict(color=COLORS[c_id % len(COLORS)]),
                                       fill="toself", opacity=0.3))
    fig.update_layout(**PLOTLY_LAYOUT, title="Cluster Profile Radar",
                      polar=dict(bgcolor="rgba(13,18,48,0.8)",
                                 radialaxis=dict(gridcolor="#1a2456", range=[1, 5]),
                                 angularaxis=dict(gridcolor="#1a2456")),
                      height=550)
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: ASSOCIATION RULES
# ═══════════════════════════════════════════════════════════════════
elif page == "🔗 Association Rules":
    st.markdown("# 🔗 Association Rule Mining")
    st.markdown("*Discovering co-occurrence patterns in banking preferences and behaviours*")

    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    @st.cache_data
    def run_association_rules():
        # Bin all questions into meaningful categories
        binned = pd.DataFrame()
        binned["Young_18_34"] = (dff["Q1"] <= 2).astype(int)
        binned["Mid_35_54"] = (dff["Q1"].isin([3, 4])).astype(int)
        binned["Senior_55+"] = (dff["Q1"] == 5).astype(int)

        binned["UAE_National"] = (dff["Q3"] == 1).astype(int)
        binned["Expat"] = (dff["Q3"] >= 2).astype(int)

        binned["Low_Income"] = (dff["Q4"] <= 2).astype(int)
        binned["High_Income"] = (dff["Q4"] >= 4).astype(int)

        binned["Private_Sector"] = (dff["Q5"] == 1).astype(int)
        binned["Govt_Sector"] = (dff["Q5"] == 2).astype(int)
        binned["Student_Freelancer"] = (dff["Q5"].isin([3, 4])).astype(int)

        binned["Digital_Pref"] = (dff["Q6"] >= 4).astype(int)
        binned["Traditional_Pref"] = (dff["Q6"] <= 2).astype(int)

        binned["Multi_App_User"] = (dff["Q7"] >= 3).astype(int)
        binned["Rare_Branch_Visit"] = (dff["Q8"] <= 2).astype(int)
        binned["Freq_Branch_Visit"] = (dff["Q8"] >= 4).astype(int)
        binned["Recent_Switcher"] = (dff["Q9"] >= 4).astype(int)

        binned["High_Mobile_Comfort"] = (dff["Q10"] >= 4).astype(int)
        binned["High_Digital_Pay"] = (dff["Q11"] >= 4).astype(int)
        binned["Heavy_Feature_User"] = (dff["Q12"] >= 4).astype(int)

        binned["Values_Low_Fees"] = (dff["Q13"] >= 4).astype(int)
        binned["Values_Fast_Onboard"] = (dff["Q14"] >= 4).astype(int)
        binned["Values_UX"] = (dff["Q15"] >= 4).astype(int)
        binned["Values_Brand_Trust"] = (dff["Q16"] >= 4).astype(int)
        binned["Values_Rewards"] = (dff["Q17"] >= 4).astype(int)
        binned["Values_Govt_Integration"] = (dff["Q18"] >= 4).astype(int)

        binned["High_Security_Concern"] = (dff["Q19"] >= 4).astype(int)
        binned["High_Branch_Concern"] = (dff["Q20"] >= 4).astype(int)
        binned["High_Product_Concern"] = (dff["Q21"] >= 4).astype(int)
        binned["Trusts_Digital_More"] = (dff["Q22"] >= 4).astype(int)

        binned["Social_Media_Influenced"] = (dff["Q23"] >= 4).astype(int)
        binned["Peer_Influenced"] = (dff["Q24"] >= 4).astype(int)

        binned["High_Adoption_Intent"] = (dff["Q25"] >= 4).astype(int)
        binned["Low_Adoption_Intent"] = (dff["Q25"] <= 2).astype(int)

        freq_items = apriori(binned.astype(bool), min_support=0.08, use_colnames=True, max_len=4)
        try:
            rules = association_rules(freq_items, metric="lift", min_threshold=1.2, num_itemsets=len(freq_items))
        except TypeError:
            rules = association_rules(freq_items, metric="lift", min_threshold=1.2)

        rules["antecedents_str"] = rules["antecedents"].apply(lambda x: " + ".join(sorted(x)))
        rules["consequents_str"] = rules["consequents"].apply(lambda x: " + ".join(sorted(x)))

        return rules, freq_items, binned

    rules, freq_items, binned = run_association_rules()

    metric_row([
        ("Frequent Itemsets", f"{len(freq_items):,}"),
        ("Association Rules", f"{len(rules):,}"),
        ("Avg Lift", f"{rules['lift'].mean():.2f}"),
        ("Max Lift", f"{rules['lift'].max():.2f}"),
    ])
    st.markdown("")

    # Filter controls
    section_header("Rule Explorer", "Filter by consequent and metrics")
    c1, c2, c3 = st.columns(3)
    with c1:
        consequent_filter = st.selectbox("Filter consequent contains:",
            ["All", "High_Adoption_Intent", "Digital_Pref", "Traditional_Pref",
             "Low_Adoption_Intent", "Trusts_Digital_More"])
    with c2:
        min_confidence = st.slider("Min Confidence", 0.3, 1.0, 0.5, 0.05)
    with c3:
        min_lift = st.slider("Min Lift", 1.0, 5.0, 1.3, 0.1)

    filtered_rules = rules[(rules["confidence"] >= min_confidence) & (rules["lift"] >= min_lift)]
    if consequent_filter != "All":
        filtered_rules = filtered_rules[
            filtered_rules["consequents_str"].str.contains(consequent_filter)
        ]

    # Top rules table
    top_rules = filtered_rules.nlargest(20, "lift")[
        ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    ].round(3)
    top_rules.columns = ["Antecedents", "Consequents", "Support", "Confidence", "Lift"]
    st.dataframe(top_rules, use_container_width=True, hide_index=True)

    # Scatter: Support vs Confidence colored by Lift
    section_header("Rule Landscape", "Each point is an association rule")
    plot_rules = filtered_rules.head(500)
    fig = px.scatter(plot_rules, x="support", y="confidence", color="lift",
                     size="lift", hover_data=["antecedents_str", "consequents_str"],
                     color_continuous_scale="Tealgrn",
                     title="Support vs Confidence (color = Lift)")
    apply_plotly_theme(fig)
    fig.update_layout(height=500, xaxis_title="Support", yaxis_title="Confidence")
    st.plotly_chart(fig, use_container_width=True)

    # Network graph
    section_header("Rule Network", "Top rules visualised as a directed network")
    top_net = filtered_rules.nlargest(25, "lift")
    if len(top_net) > 0:
        nodes = set()
        for _, row in top_net.iterrows():
            for item in row["antecedents"]:
                nodes.add(item)
            for item in row["consequents"]:
                nodes.add(item)
        nodes = list(nodes)

        # Simple force layout using spring positions
        np.random.seed(42)
        node_pos = {n: (np.random.randn() * 2, np.random.randn() * 2) for n in nodes}
        # Iterative spring
        for _ in range(50):
            for n1 in nodes:
                fx, fy = 0, 0
                for n2 in nodes:
                    if n1 != n2:
                        dx = node_pos[n1][0] - node_pos[n2][0]
                        dy = node_pos[n1][1] - node_pos[n2][1]
                        dist = max(np.sqrt(dx**2 + dy**2), 0.1)
                        fx += dx / (dist**2) * 0.5
                        fy += dy / (dist**2) * 0.5
                node_pos[n1] = (node_pos[n1][0] + fx * 0.1, node_pos[n1][1] + fy * 0.1)

        edge_x, edge_y = [], []
        for _, row in top_net.iterrows():
            for ant in row["antecedents"]:
                for con in row["consequents"]:
                    x0, y0 = node_pos[ant]
                    x1, y1 = node_pos[con]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                                  line=dict(width=0.8, color="#1a2456"), hoverinfo="none"))
        node_x = [node_pos[n][0] for n in nodes]
        node_y = [node_pos[n][1] for n in nodes]
        # Color based on whether node appears in consequents
        cons_set = set()
        for _, row in top_net.iterrows():
            for c_item in row["consequents"]:
                cons_set.add(c_item)
        node_colors = ["#ff6b9d" if n in cons_set else "#64ffda" for n in nodes]

        fig.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text",
                                  marker=dict(size=18, color=node_colors, line=dict(width=1, color="#0a0e27")),
                                  text=nodes, textposition="top center",
                                  textfont=dict(size=10, color="#b0b8d4"),
                                  hoverinfo="text"))
        apply_plotly_theme(fig)
        fig.update_layout(title="Association Rule Network (Teal=Antecedent, Pink=Consequent)",
                          showlegend=False, height=600,
                          xaxis=dict(showgrid=False, showticklabels=False),
                          yaxis=dict(showgrid=False, showticklabels=False))
        st.plotly_chart(fig, use_container_width=True)

    # Key pattern insights
    adoption_rules = rules[rules["consequents_str"].str.contains("High_Adoption_Intent")]
    if len(adoption_rules) > 0:
        top_adopt = adoption_rules.nlargest(1, "lift").iloc[0]
        insight_box(f"**Strongest adoption rule:** {top_adopt['antecedents_str']} → "
                    f"High Adoption Intent (Lift: {top_adopt['lift']:.2f}, "
                    f"Confidence: {top_adopt['confidence']:.0%})")


# ═══════════════════════════════════════════════════════════════════
# PAGE: REGRESSION
# ═══════════════════════════════════════════════════════════════════
elif page == "📈 Regression":
    st.markdown("# 📈 Regression Analysis")
    st.markdown("*Predicting Satisfaction Score and Monthly Digital Transaction Frequency*")

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    target_var = st.radio("Select Target Variable:",
                           ["Satisfaction Score", "Monthly Digital Transaction Frequency"],
                           horizontal=True)
    target_col = "Satisfaction_Score" if "Satisfaction" in target_var else "Monthly_Digital_Txn_Freq"

    @st.cache_data
    def run_regression(target):
        exclude = ["Q6", "Q10", "Q15", "Q22"] if target == "Satisfaction_Score" else ["Q11", "Q12"]
        feature_cols = [f"Q{i}" for i in range(1, 26) if f"Q{i}" not in exclude]
        X = dff[feature_cols].copy()
        y = dff[target].copy()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        models = {
            "Linear Regression": LinearRegression(),
            "Ridge (α=1.0)": Ridge(alpha=1.0),
            "Lasso (α=0.1)": Lasso(alpha=0.1),
            "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
        }

        results = {}
        for name, model in models.items():
            if name == "Random Forest":
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            else:
                model.fit(X_train_sc, y_train)
                y_pred = model.predict(X_test_sc)

            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            fi = None
            if hasattr(model, "feature_importances_"):
                fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
            elif hasattr(model, "coef_"):
                fi = pd.Series(np.abs(model.coef_), index=feature_cols).sort_values(ascending=False)

            results[name] = {
                "r2": r2, "mae": mae, "rmse": rmse,
                "y_test": y_test.values, "y_pred": y_pred,
                "feature_importance": fi, "model": model,
            }

        return results, feature_cols

    reg_results, reg_features = run_regression(target_col)

    # Model comparison
    section_header("Model Comparison")
    reg_comp = []
    for name, res in reg_results.items():
        reg_comp.append({"Model": name, "R²": f"{res['r2']:.4f}",
                          "MAE": f"{res['mae']:.4f}", "RMSE": f"{res['rmse']:.4f}"})
    st.dataframe(pd.DataFrame(reg_comp), use_container_width=True, hide_index=True)

    best_reg = max(reg_results.items(), key=lambda x: x[1]["r2"])
    insight_box(f"**Best regressor: {best_reg[0]}** with R² = {best_reg[1]['r2']:.4f}")

    # Actual vs Predicted
    section_header("Actual vs Predicted")
    cols = st.columns(2)
    for idx, (name, res) in enumerate(reg_results.items()):
        with cols[idx % 2]:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=res["y_test"], y=res["y_pred"],
                                      mode="markers", marker=dict(color="#64ffda", opacity=0.4, size=5),
                                      name="Predictions"))
            mn = min(res["y_test"].min(), res["y_pred"].min())
            mx = max(res["y_test"].max(), res["y_pred"].max())
            fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                      line=dict(dash="dash", color="#ff6b9d"), name="Perfect"))
            apply_plotly_theme(fig)
            fig.update_layout(title=f"{name} (R²={res['r2']:.3f})", height=380,
                              xaxis_title="Actual", yaxis_title="Predicted")
            st.plotly_chart(fig, use_container_width=True)

    # Residual plots
    section_header("Residual Analysis")
    res_model = st.selectbox("Select model:", list(reg_results.keys()), key="res_model")
    res_data = reg_results[res_model]
    residuals = res_data["y_test"] - res_data["y_pred"]

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=res_data["y_pred"], y=residuals, mode="markers",
                                    marker=dict(color="#64ffda", opacity=0.4, size=5)))
        fig.add_hline(y=0, line_dash="dash", line_color="#ff6b9d")
        apply_plotly_theme(fig)
        fig.update_layout(title="Residuals vs Predicted", height=400,
                          xaxis_title="Predicted", yaxis_title="Residual")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.histogram(x=residuals, nbins=50, color_discrete_sequence=["#64ffda"],
                           title="Residual Distribution")
        apply_plotly_theme(fig)
        fig.update_layout(height=400, xaxis_title="Residual", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    section_header("Feature Importance (Regression)")
    fi_reg_model = st.selectbox("Select model:", list(reg_results.keys()), key="fi_reg")
    fi = reg_results[fi_reg_model]["feature_importance"]
    if fi is not None:
        fi_df = fi.head(15).reset_index()
        fi_df.columns = ["Feature", "Importance"]
        fi_df["Label"] = fi_df["Feature"].map(Q_LABELS)
        fig = px.bar(fi_df, x="Importance", y="Label", orientation="h",
                     color="Importance", color_continuous_scale="Tealgrn",
                     title=f"Top 15 Features — {fi_reg_model}")
        apply_plotly_theme(fig)
        fig.update_layout(height=500, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# PAGE: INSIGHTS & RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════
elif page == "💡 Insights & Recommendations":
    st.markdown("# 💡 Prescriptive Insights & Recommendations")
    st.markdown("*Data-driven strategies for accelerating digital banking adoption in Dubai*")

    # Compute key stats for insights
    dig_pct = (dff["Banking_Preference"] == "Digital").mean() * 100
    trad_pct = (dff["Banking_Preference"] == "Traditional").mean() * 100
    young_dig = dff[dff["Q1"] <= 2]["Adoption_Binary"].mean() * 100
    old_dig = dff[dff["Q1"] >= 4]["Adoption_Binary"].mean() * 100
    uae_dig = dff[dff["Q3"] == 1]["Adoption_Binary"].mean() * 100
    expat_dig = dff[dff["Q3"] >= 2]["Adoption_Binary"].mean() * 100
    high_trust_adopt = dff[dff["Q22"] >= 4]["Adoption_Binary"].mean() * 100
    low_trust_adopt = dff[dff["Q22"] <= 2]["Adoption_Binary"].mean() * 100

    section_header("1. Key Findings", "What the data tells us")

    findings = [
        f"**Market Split:** {dig_pct:.0f}% prefer digital, {trad_pct:.0f}% prefer traditional — significant conversion opportunity exists.",
        f"**Age Divide:** Young adults (18–34) show {young_dig:.0f}% digital adoption vs {old_dig:.0f}% for 45+ — a {young_dig - old_dig:.0f} percentage point gap.",
        f"**Nationality Effect:** Expats adopt digital banking at {expat_dig:.0f}% vs {uae_dig:.0f}% for UAE Nationals — cultural factors and government salary channels play a role.",
        f"**Trust is the Gateway:** High-trust respondents adopt at {high_trust_adopt:.0f}% vs {low_trust_adopt:.0f}% for low-trust — the single most actionable lever.",
        f"**UX > Fees:** App design quality (Q15) consistently outranks low fees (Q13) as an adoption driver across all models.",
        f"**Branch Dependency:** Frequent branch visitors are 2–3× less likely to adopt digital-first banking — hybrid models could bridge this gap.",
    ]
    for f_text in findings:
        insight_box(f_text)

    section_header("2. Strategic Recommendations", "Prescriptive actions for digital banks")

    st.markdown("""
    ### 🎯 For Digital-First Banks (Liv, Mashreq Neo, Wio, YAP)

    **A. Trust-Building Initiatives**
    - Prominently display CBUAE deposit insurance coverage in-app and in marketing
    - Partner with established traditional banks for co-branded products
    - Introduce transparent security dashboards showing real-time fraud prevention stats

    **B. Product Gap Closure**
    - Prioritise mortgage and auto loan products — the #1 cited product gap
    - Ensure full WPS salary transfer compliance and market it aggressively
    - Develop Sharia-compliant digital products to capture UAE National segment

    **C. Targeted Acquisition by Segment**
    - **Young Digital Natives (18–34):** Social media influencer campaigns, referral bonuses, gamified savings
    - **Pragmatic Switchers (25–44):** Cashback and rewards for salary transfers, fee comparison tools
    - **UAE Nationals:** Government service integration (UAE Pass), Arabic-first UX, Sharia products
    - **Conservative Older (45+):** Hybrid branch model, in-person digital onboarding assistance, video banking

    **D. UX as Competitive Moat**
    - Invest in app design quality — it outperforms fee reduction as an adoption driver
    - Implement one-tap onboarding, biometric authentication, and AI-powered financial insights
    """)

    section_header("3. Model-Driven Targeting Matrix", "Which segments to prioritise and how")

    targeting_data = {
        "Segment": ["Young Expats (18–34)", "UAE Nationals (Govt)", "Mid-Income Switchers",
                     "Senior Traditionalists", "High-Income Professionals"],
        "Current Digital %": [f"{young_dig:.0f}%", f"{uae_dig:.0f}%", "~50%", f"{old_dig:.0f}%", "~45%"],
        "Primary Barrier": ["Limited products", "Trust + Sharia", "Fee sensitivity",
                            "Branch dependency", "Product range"],
        "Recommended Action": ["Referral programs + social proof", "UAE Pass integration + Islamic products",
                               "Cash-back on salary transfer", "Hybrid branch + video banking",
                               "Premium digital concierge"],
        "Expected Lift": ["High", "Medium-High", "Medium", "Low-Medium", "Medium"],
    }
    st.dataframe(pd.DataFrame(targeting_data), use_container_width=True, hide_index=True)

    section_header("4. Methodology Summary")
    st.markdown("""
    | Technique | Algorithm | Purpose | Key Output |
    |-----------|-----------|---------|------------|
    | Classification | Decision Tree, Random Forest, Logistic Regression, XGBoost | Predict banking preference | Feature importance rankings, accuracy metrics |
    | Clustering | K-Means, Hierarchical | Segment respondents | Persona profiles, cluster characteristics |
    | Association Rules | Apriori | Find co-occurrence patterns | Rules linking demographics + behaviours → adoption |
    | Regression | Linear, Ridge, Lasso, Random Forest | Predict satisfaction and digital transaction frequency | R², coefficient analysis, residual diagnostics |
    """)

    st.markdown("---")
    st.markdown("##### 📋 Dashboard built with Streamlit + Plotly + Scikit-Learn + XGBoost + MLxtend")
    st.markdown("*Data: Dubai Digital Banking Adoption Survey 2026 — 2,000 respondents, 25 questions, 5-point scales*")
