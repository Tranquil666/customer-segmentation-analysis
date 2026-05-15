"""RFM (Recency, Frequency, Monetary) segmentation."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.logger import get_logger

log = get_logger(__name__)

SEGMENTS = {
    r"55[45]|5[45]5|[45][45][45]": "Champions",
    r"[34][45][45]|[45][34][45]|[45][45][34]": "Loyal Customers",
    r"[45][34][34]|[34][45][34]|[34][34][45]": "Potential Loyalists",
    r"51[12]|41[12]|31[12]": "New Customers",
    r"[45][12][12]|[45][12][34]|[45][34][12]": "Promising",
    r"33[34]|3[34]3|[34]33": "Need Attention",
    r"[12][45][45]|[12][45][34]|[12][34][45]": "At Risk",
    r"1[45][45]|1[45][34]|1[34][45]": "Cannot Lose Them",
    r"[12][12][34]|[12][34][12]|[34][12][12]": "About to Sleep",
    r"[12][12][12]": "Lost",
}


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp = None) -> pd.DataFrame:
    if snapshot_date is None:
        snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    rfm["Recency"] = (snapshot_date - rfm["LastPurchase"]).dt.days
    rfm = rfm.drop(columns=["LastPurchase"])

    # score 1–5 (5 = best for F and M, 5 = most recent for R)
    rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1])
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1, 2, 3, 4, 5])

    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str)
        + rfm["F_Score"].astype(str)
        + rfm["M_Score"].astype(str)
    )
    rfm["RFM_Total"] = (
        rfm["R_Score"].astype(int)
        + rfm["F_Score"].astype(int)
        + rfm["M_Score"].astype(int)
    )
    rfm["Segment"] = rfm["RFM_Score"].apply(_assign_segment)

    log.info("Scored %d customers", len(rfm))
    log.info("\n%s", rfm["Segment"].value_counts().to_string())
    return rfm


def _assign_segment(score: str) -> str:
    import re
    for pattern, name in SEGMENTS.items():
        if re.match(pattern, score):
            return name
    return "Other"


def plot_rfm_distribution(rfm: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, color in zip(axes, ["Recency", "Frequency", "Monetary"], ["#4C72B0", "#55A868", "#C44E52"]):
        data = rfm[col].clip(upper=rfm[col].quantile(0.99))
        ax.hist(data, bins=50, color=color, edgecolor="white", linewidth=0.4)
        ax.set_title(col, fontsize=13, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("RFM Feature Distributions", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "rfm_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved rfm_distributions.png")


def plot_segment_treemap(rfm: pd.DataFrame, out_dir: str) -> None:
    counts = rfm["Segment"].value_counts()
    revenue = rfm.groupby("Segment")["Monetary"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    palette = sns.color_palette("tab10", len(counts))

    for ax, series, title in zip(axes, [counts, revenue], ["Customer Count", "Total Revenue ($)"]):
        bars = ax.barh(series.index[::-1], series.values[::-1], color=palette[::-1])
        ax.set_xlabel(title)
        ax.set_title(f"Segments by {title}", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        for bar, val in zip(bars, series.values[::-1]):
            ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:,.0f}", va="center", fontsize=8)

    plt.suptitle("RFM Customer Segments", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "rfm_segments.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved rfm_segments.png")


def plot_rfm_heatmap(rfm: pd.DataFrame, out_dir: str) -> None:
    pivot = rfm.pivot_table(
        values="Monetary", index="R_Score", columns="F_Score",
        aggfunc="mean", observed=False
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax,
                cbar_kws={"label": "Avg. Revenue ($)"})
    ax.set_title("Avg Revenue by Recency × Frequency Score", fontweight="bold")
    ax.set_xlabel("Frequency Score")
    ax.set_ylabel("Recency Score")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "rfm_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved rfm_heatmap.png")
