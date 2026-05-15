"""
Streamlit dashboard — Customer Segmentation & Retention Analysis.

Run: streamlit run app.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

OUTPUTS = os.path.join(ROOT, "outputs")
FIGURES = os.path.join(OUTPUTS, "figures")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa; border-radius: 10px; padding: 16px 20px;
    border-left: 4px solid #4C72B0; margin-bottom: 8px;
}
.metric-val { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
.metric-lbl { font-size: 0.85rem; color: #6c757d; margin-top: 2px; }
section[data-testid="stSidebar"] { background: #1a1a2e; }
section[data-testid="stSidebar"] * { color: #e9ecef !important; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    data = {}
    for name, path in [
        ("rfm", os.path.join(OUTPUTS, "rfm_segments.csv")),
        ("churn", os.path.join(OUTPUTS, "churn_features.csv")),
        ("recs", os.path.join(OUTPUTS, "recommendations.csv")),
        ("cohort_matrix", os.path.join(OUTPUTS, "cohort_matrix.csv")),
        ("retention", os.path.join(OUTPUTS, "retention_rates.csv")),
        ("clv", os.path.join(OUTPUTS, "clv_summary.csv")),
    ]:
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0 if "cohort" in name or "retention" in name else None)
            data[name] = df
    return data


def fig_to_st(path: str):
    if os.path.exists(path):
        st.image(path, use_container_width=True)
    else:
        st.info(f"Run `python main.py` first to generate this chart.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("📊 Customer Analytics")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "RFM Segments", "Clustering", "Cohort Retention", "CLV Analysis",
     "Churn Prediction", "Survival Analysis", "Recommendations"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("UCI Online Retail | Dec 2010 – Dec 2011")

data = load_data()


# ── Overview ──────────────────────────────────────────────────────────────────
if page == "Overview":
    st.title("Customer Segmentation & Retention Analysis")
    st.markdown("**UCI Online Retail dataset** — 541K transactions across 4,338 customers.")
    st.markdown("---")

    rfm = data.get("rfm")
    churn = data.get("churn")
    clv = data.get("clv")
    recs = data.get("recs")

    c1, c2, c3, c4 = st.columns(4)
    if rfm is not None:
        c1.metric("Total Customers", f"{len(rfm):,}")
        c2.metric("Customer Segments", rfm["Segment"].nunique() if "Segment" in rfm.columns else "—")
        champions = (rfm["Segment"] == "Champions").sum() if "Segment" in rfm.columns else 0
        c3.metric("Champions", f"{champions:,} ({champions/len(rfm):.1%})")
    if churn is not None and "Churned" in churn.columns:
        c4.metric("Churn Rate", f"{churn['Churned'].mean():.1%}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("RFM Segment Distribution")
        fig_to_st(os.path.join(FIGURES, "rfm_segments.png"))
    with c2:
        st.subheader("Cluster Profiles")
        fig_to_st(os.path.join(FIGURES, "cluster_radar.png"))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average Cohort Retention")
        fig_to_st(os.path.join(FIGURES, "cohort_avg_retention.png"))
    with c2:
        st.subheader("Churn Risk Tiers")
        fig_to_st(os.path.join(FIGURES, "churn_risk_tiers.png"))


# ── RFM Segments ─────────────────────────────────────────────────────────────
elif page == "RFM Segments":
    st.title("RFM Segmentation")

    rfm = data.get("rfm")
    if rfm is None:
        st.warning("Run `python main.py` to generate outputs.")
        st.stop()

    # Filters
    c1, c2, c3 = st.columns(3)
    seg_filter = c1.multiselect("Segment", sorted(rfm["Segment"].unique()),
                                default=list(rfm["Segment"].unique()))
    r_range = c2.slider("Recency (days)", int(rfm["Recency"].min()),
                        int(rfm["Recency"].max()),
                        (int(rfm["Recency"].min()), int(rfm["Recency"].max())))
    m_range = c3.slider("Monetary ($)", 0, int(rfm["Monetary"].quantile(0.99)),
                        (0, int(rfm["Monetary"].quantile(0.99))))

    mask = (
        rfm["Segment"].isin(seg_filter) &
        rfm["Recency"].between(*r_range) &
        rfm["Monetary"].between(*m_range)
    )
    filtered = rfm[mask]
    st.caption(f"Showing **{len(filtered):,}** of {len(rfm):,} customers")

    c1, c2 = st.columns(2)
    with c1:
        fig_to_st(os.path.join(FIGURES, "rfm_distributions.png"))
    with c2:
        fig_to_st(os.path.join(FIGURES, "rfm_heatmap.png"))

    st.subheader("Segment Breakdown")
    fig_to_st(os.path.join(FIGURES, "rfm_segments.png"))

    st.subheader("Customer Table")
    show_cols = [c for c in ["CustomerID", "Segment", "Recency", "Frequency", "Monetary",
                              "RFM_Score", "RFM_Total", "Cluster"]
                 if c in filtered.columns]
    st.dataframe(
        filtered[show_cols].sort_values("RFM_Total", ascending=False),
        use_container_width=True, height=350
    )


# ── Clustering ────────────────────────────────────────────────────────────────
elif page == "Clustering":
    st.title("K-Means / GMM Clustering")

    c1, c2 = st.columns(2)
    with c1:
        fig_to_st(os.path.join(FIGURES, "cluster_elbow_silhouette.png"))
    with c2:
        fig_to_st(os.path.join(FIGURES, "cluster_pca.png"))

    c1, c2 = st.columns(2)
    with c1:
        fig_to_st(os.path.join(FIGURES, "cluster_radar.png"))
    with c2:
        fig_to_st(os.path.join(FIGURES, "cluster_silhouette.png"))

    st.subheader("RFM Distribution by Cluster")
    fig_to_st(os.path.join(FIGURES, "cluster_boxplots.png"))

    rfm = data.get("rfm")
    if rfm is not None and "Cluster" in rfm.columns:
        st.subheader("Cluster Summary")
        profile_cols = [c for c in ["Recency", "Frequency", "Monetary", "CLV"] if c in rfm.columns]
        profile = rfm.groupby("Cluster")[profile_cols].mean().round(1)
        profile["Count"] = rfm.groupby("Cluster").size()
        st.dataframe(profile, use_container_width=True)


# ── Cohort Retention ──────────────────────────────────────────────────────────
elif page == "Cohort Retention":
    st.title("Cohort Retention Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Customer Retention", "Revenue Retention", "Retention Curves", "Win-Back"]
    )
    with tab1:
        fig_to_st(os.path.join(FIGURES, "cohort_retention_heatmap.png"))
    with tab2:
        fig_to_st(os.path.join(FIGURES, "cohort_retention_heatmap_revenue.png"))
        fig_to_st(os.path.join(FIGURES, "cohort_cust_vs_rev_retention.png"))
    with tab3:
        fig_to_st(os.path.join(FIGURES, "cohort_retention_curves.png"))
        fig_to_st(os.path.join(FIGURES, "cohort_avg_retention.png"))
    with tab4:
        fig_to_st(os.path.join(FIGURES, "cohort_winback.png"))

    ret = data.get("retention")
    if ret is not None:
        st.subheader("Retention Rate Table")
        st.dataframe(
            ret.style.background_gradient(cmap="YlGnBu", axis=None).format("{:.1%}", na_rep="—"),
            use_container_width=True, height=350
        )


# ── CLV Analysis ──────────────────────────────────────────────────────────────
elif page == "CLV Analysis":
    st.title("Customer Lifetime Value (BG/NBD + Gamma-Gamma)")

    fig_to_st(os.path.join(FIGURES, "clv_analysis.png"))

    clv = data.get("clv")
    if clv is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Median CLV (12m)", f"${clv['CLV'].median():,.2f}")
        c2.metric("Mean CLV (12m)", f"${clv['CLV'].mean():,.2f}")
        c3.metric("Total Predicted Revenue", f"${clv['CLV'].sum():,.0f}")
        if "CLV_Tier" in clv.columns:
            plat = (clv["CLV_Tier"] == "Platinum").sum()
            c4.metric("Platinum Tier", f"{plat:,} ({plat/len(clv):.1%})")

        st.subheader("Top 20 Customers by CLV")
        show_cols = [c for c in ["CustomerID", "CLV", "CLV_Tier", "PAlive",
                                  "PredictedPurchases", "frequency", "monetary_value"]
                     if c in clv.columns]
        st.dataframe(
            clv[show_cols].nlargest(20, "CLV").reset_index(drop=True),
            use_container_width=True,
        )


# ── Churn Prediction ──────────────────────────────────────────────────────────
elif page == "Churn Prediction":
    st.title("Churn Prediction — Ensemble Model")
    st.caption("XGBoost + LightGBM + Logistic Regression | Threshold tuned via Youden's J")

    tab1, tab2 = st.tabs(["Model Evaluation", "Feature Importance"])
    with tab1:
        fig_to_st(os.path.join(FIGURES, "churn_evaluation.png"))
    with tab2:
        fig_to_st(os.path.join(FIGURES, "churn_feature_importance.png"))

    fig_to_st(os.path.join(FIGURES, "churn_risk_tiers.png"))

    churn = data.get("churn")
    if churn is not None and "ChurnProbability" in churn.columns:
        st.subheader("Explore Churn Threshold")
        threshold = st.slider("Classification Threshold", 0.1, 0.9, 0.5, 0.01)
        predicted = (churn["ChurnProbability"] >= threshold).sum()
        st.info(f"At threshold **{threshold:.2f}**: **{predicted:,}** customers flagged as churned "
                f"({predicted/len(churn):.1%} of base)")


# ── Survival Analysis ─────────────────────────────────────────────────────────
elif page == "Survival Analysis":
    st.title("Survival Analysis — Time to Churn")
    st.caption("Kaplan-Meier curves by RFM segment + Cox Proportional Hazards model")

    c1, c2 = st.columns(2)
    with c1:
        fig_to_st(os.path.join(FIGURES, "survival_km.png"))
    with c2:
        fig_to_st(os.path.join(FIGURES, "survival_cox.png"))

    st.info("**Cox PH interpretation:** a positive coefficient = higher hazard (faster churn). "
            "Recency ↑ → churn risk ↑. Frequency ↑ → churn risk ↓.")


# ── Recommendations ───────────────────────────────────────────────────────────
elif page == "Recommendations":
    st.title("Actionable Customer Recommendations")

    fig_to_st(os.path.join(FIGURES, "recommendations_summary.png"))

    recs = data.get("recs")
    if recs is None:
        st.warning("Run `python main.py` to generate outputs.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    priority_filter = c1.multiselect(
        "Priority", sorted(recs["Priority"].unique()), default=sorted(recs["Priority"].unique())
    )
    segment_filter = c2.multiselect(
        "Segment", sorted(recs["Segment"].unique()) if "Segment" in recs.columns else [],
        default=sorted(recs["Segment"].unique()) if "Segment" in recs.columns else [],
    )
    risk_filter = c3.multiselect(
        "Churn Risk", ["Very Low", "Low", "Medium", "High", "Very High"],
        default=["High", "Very High"],
    )

    mask = recs["Priority"].isin(priority_filter)
    if "Segment" in recs.columns and segment_filter:
        mask &= recs["Segment"].isin(segment_filter)
    if "ChurnRisk" in recs.columns and risk_filter:
        mask &= recs["ChurnRisk"].isin(risk_filter)

    filtered = recs[mask]
    st.caption(f"Showing **{len(filtered):,}** customers")

    show_cols = [c for c in [
        "CustomerID", "Segment", "ChurnRisk", "ChurnProbability",
        "CLV_Tier", "CLV", "Priority", "Channel", "RecommendedAction",
    ] if c in filtered.columns]

    def highlight_priority(val):
        colors = {1: "#ffcccc", 2: "#ffe5cc", 3: "#fffacc", 4: "#ccf0cc", 5: "#e0e0e0"}
        return f"background-color: {colors.get(val, '')}"

    if "Priority" in filtered.columns:
        st.dataframe(
            filtered[show_cols].style.applymap(highlight_priority, subset=["Priority"]),
            use_container_width=True, height=450,
        )
    else:
        st.dataframe(filtered[show_cols], use_container_width=True, height=450)

    # Download
    csv = filtered[show_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download Filtered Recommendations (CSV)",
        csv,
        "filtered_recommendations.csv",
        "text/csv",
    )
