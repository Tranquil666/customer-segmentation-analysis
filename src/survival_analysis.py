"""
Survival Analysis — time-to-churn.

Kaplan-Meier: non-parametric survival curves by RFM segment.
Cox PH      : covariate effects (Recency, Frequency, Monetary) on hazard.

Duration = days between first and last purchase (or censored at snapshot).
Event    = 1 if customer has NOT purchased in the last CHURN_DAYS (churned).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from src.logger import get_logger

log = get_logger(__name__)

CHURN_DAYS = 90


def build_survival_df(df: pd.DataFrame, min_purchases: int = 2) -> pd.DataFrame:
    snapshot = df["InvoiceDate"].max()

    agg = (
        df.groupby("CustomerID")
        .agg(
            FirstPurchase=("InvoiceDate", "min"),
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    agg = agg[agg["Frequency"] >= min_purchases].copy()

    agg["Duration"] = (agg["LastPurchase"] - agg["FirstPurchase"]).dt.days + 1
    agg["Recency"] = (snapshot - agg["LastPurchase"]).dt.days
    agg["Churned"] = (agg["Recency"] >= CHURN_DAYS).astype(int)
    agg["LogMonetary"] = np.log1p(agg["Monetary"])
    agg["LogFrequency"] = np.log1p(agg["Frequency"])
    agg = agg.drop(columns=["FirstPurchase", "LastPurchase"])

    log.info(
        "Survival dataset: %d customers | churn rate: %.1f%%",
        len(agg), agg["Churned"].mean() * 100,
    )
    return agg


def fit_kaplan_meier(
    surv_df: pd.DataFrame,
    rfm: pd.DataFrame,
    out_dir: str,
) -> dict:
    df = surv_df.merge(rfm[["CustomerID", "Segment"]], on="CustomerID", how="left")

    # group sparse segments
    top_segments = df["Segment"].value_counts().head(5).index.tolist()
    df["SegmentGroup"] = df["Segment"].where(df["Segment"].isin(top_segments), other="Other")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    palette = sns.color_palette("tab10", df["SegmentGroup"].nunique())
    fitters = {}

    for ax, (title, groupcol) in zip(axes, [
        ("Overall Survival Curve", None),
        ("Survival by RFM Segment", "SegmentGroup"),
    ]):
        if groupcol is None:
            kmf = KaplanMeierFitter()
            kmf.fit(df["Duration"], event_observed=df["Churned"], label="All Customers")
            kmf.plot_survival_function(ax=ax, ci_show=True, color="#4C72B0")
            fitters["overall"] = kmf
        else:
            groups = df[groupcol].unique()
            for i, grp in enumerate(sorted(groups)):
                mask = df[groupcol] == grp
                kmf = KaplanMeierFitter()
                kmf.fit(df.loc[mask, "Duration"], event_observed=df.loc[mask, "Churned"], label=grp)
                kmf.plot_survival_function(ax=ax, ci_show=False, color=palette[i])
                fitters[grp] = kmf

        ax.set_xlabel("Days (Customer Lifespan)")
        ax.set_ylabel("Survival Probability")
        ax.set_title(title, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 1.05)

    plt.suptitle("Kaplan-Meier Survival Analysis", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "survival_km.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved survival_km.png")

    # log-rank test between top 2 segments
    if len(top_segments) >= 2:
        s1, s2 = top_segments[0], top_segments[1]
        g1 = df[df["SegmentGroup"] == s1]
        g2 = df[df["SegmentGroup"] == s2]
        result = logrank_test(g1["Duration"], g2["Duration"],
                              event_observed_A=g1["Churned"],
                              event_observed_B=g2["Churned"])
        log.info(
            "Log-rank test %s vs %s: p=%.4f", s1, s2, result.p_value
        )

    return fitters


def fit_cox_ph(surv_df: pd.DataFrame, out_dir: str) -> CoxPHFitter:
    cox_cols = ["Duration", "Churned", "LogFrequency", "LogMonetary", "Recency"]
    cox_df = surv_df[cox_cols].dropna().copy()

    # normalise covariates for coefficient interpretability
    for col in ["LogFrequency", "LogMonetary", "Recency"]:
        cox_df[col] = (cox_df[col] - cox_df[col].mean()) / (cox_df[col].std() + 1e-9)

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(cox_df, duration_col="Duration", event_col="Churned")

    log.info("Cox PH summary:\n%s", cph.summary[["coef", "exp(coef)", "p"]].to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    cph.plot(ax=ax)
    ax.set_title("Cox PH — Hazard Ratios (95% CI)", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "survival_cox.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved survival_cox.png")

    return cph
