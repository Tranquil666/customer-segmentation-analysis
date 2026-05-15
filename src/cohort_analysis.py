"""
Cohort retention analysis — customer count + revenue retention + win-back analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.logger import get_logger

log = get_logger(__name__)


# ── Cohort matrices ───────────────────────────────────────────────────────────

def build_cohort_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
    first_purchase = df.groupby("CustomerID")["InvoiceMonth"].min().rename("CohortMonth")
    df = df.join(first_purchase, on="CustomerID")
    df["CohortIndex"] = (df["InvoiceMonth"] - df["CohortMonth"]).apply(lambda x: x.n)

    cohort_data = (
        df.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
        .nunique()
        .reset_index()
        .rename(columns={"CustomerID": "Customers"})
    )
    cohort_matrix = cohort_data.pivot(index="CohortMonth", columns="CohortIndex", values="Customers")
    cohort_sizes = cohort_matrix.iloc[:, 0]
    retention = cohort_matrix.divide(cohort_sizes, axis=0).round(4)

    log.info("Built %d cohorts × %d periods", len(cohort_matrix), cohort_matrix.shape[1])
    return cohort_matrix, retention


def build_revenue_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Revenue-weighted cohort: what fraction of cohort-0 revenue returns each month."""
    df = df.copy()
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")
    first_purchase = df.groupby("CustomerID")["InvoiceMonth"].min().rename("CohortMonth")
    df = df.join(first_purchase, on="CustomerID")
    df["CohortIndex"] = (df["InvoiceMonth"] - df["CohortMonth"]).apply(lambda x: x.n)

    rev_data = (
        df.groupby(["CohortMonth", "CohortIndex"])["Revenue"]
        .sum()
        .reset_index()
    )
    rev_matrix = rev_data.pivot(index="CohortMonth", columns="CohortIndex", values="Revenue")
    rev_sizes = rev_matrix.iloc[:, 0]
    rev_retention = rev_matrix.divide(rev_sizes, axis=0).round(4)

    log.info("Revenue cohort matrix built (%d × %d)", len(rev_matrix), rev_matrix.shape[1])
    return rev_matrix, rev_retention


# ── Win-back analysis ─────────────────────────────────────────────────────────

def winback_analysis(df: pd.DataFrame, gap_days: int = 90) -> pd.DataFrame:
    """
    Identify customers who churned (gap > gap_days) but later returned.
    Returns per-customer re-engagement stats.
    """
    df = df.copy().sort_values(["CustomerID", "InvoiceDate"])
    df["PrevPurchase"] = df.groupby("CustomerID")["InvoiceDate"].shift(1)
    df["Gap"] = (df["InvoiceDate"] - df["PrevPurchase"]).dt.days

    # a win-back event = gap > gap_days followed by a new purchase
    winback_events = df[df["Gap"] > gap_days].copy()
    winback_events["WinBackRevenue"] = winback_events["Revenue"]

    wb_summary = (
        winback_events.groupby("CustomerID")
        .agg(
            WinBacks=("InvoiceDate", "count"),
            AvgGapDays=("Gap", "mean"),
            TotalWinBackRevenue=("WinBackRevenue", "sum"),
            LastWinBackDate=("InvoiceDate", "max"),
        )
        .reset_index()
    )

    log.info(
        "Win-back: %d customers re-engaged (gap > %dd) | avg gap: %.0f days",
        len(wb_summary),
        gap_days,
        wb_summary["AvgGapDays"].mean(),
    )
    return wb_summary


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_retention_heatmap(retention: pd.DataFrame, out_dir: str, label: str = "Customer") -> None:
    fig, ax = plt.subplots(figsize=(18, 10))
    mask = retention.isnull()
    annot = retention.map(lambda v: f"{v:.0%}" if pd.notna(v) else "")
    sns.heatmap(
        retention, annot=annot, fmt="", cmap="YlGnBu",
        vmin=0, vmax=1, mask=mask, linewidths=0.3, ax=ax,
        cbar_kws={"label": "Retention Rate", "shrink": 0.6},
        annot_kws={"size": 8},
    )
    ax.set_title(f"Monthly Cohort {label} Retention", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Acquisition Cohort")
    plt.tight_layout()
    fname = f"cohort_retention_heatmap{'_revenue' if label == 'Revenue' else ''}.png"
    fig.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", fname)


def plot_retention_curves(retention: pd.DataFrame, out_dir: str, n_cohorts: int = 12) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    palette = sns.color_palette("husl", n_cohorts)
    for i, (cohort, row) in enumerate(retention.iloc[:n_cohorts].iterrows()):
        valid = row.dropna()
        ax.plot(valid.index, valid.values * 100, "o-", lw=1.8, ms=4, alpha=0.8,
                color=palette[i], label=str(cohort))
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Retention Rate (%)")
    ax.set_title(f"Retention Curves — First {n_cohorts} Cohorts", fontweight="bold")
    ax.legend(title="Cohort", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cohort_retention_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cohort_retention_curves.png")


def plot_average_retention(retention: pd.DataFrame, out_dir: str) -> None:
    avg = retention.mean(axis=0).dropna() * 100
    std = retention.std(axis=0).dropna() * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(avg.index, avg - std, avg + std, alpha=0.2, color="#4C72B0")
    ax.plot(avg.index, avg.values, "o-", color="#4C72B0", lw=2, ms=6)
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Avg Retention Rate (%)")
    ax.set_title("Average Retention Across All Cohorts (±1 std)", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cohort_avg_retention.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cohort_avg_retention.png")


def plot_customer_vs_revenue_retention(
    cust_retention: pd.DataFrame, rev_retention: pd.DataFrame, out_dir: str
) -> None:
    """Side-by-side average retention: count vs revenue."""
    avg_cust = cust_retention.mean(axis=0).dropna() * 100
    avg_rev = rev_retention.mean(axis=0).dropna() * 100

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(avg_cust.index, avg_cust.values, "o-", color="#4C72B0", lw=2, ms=6, label="Customer Count")
    ax.plot(avg_rev.index, avg_rev.values, "s--", color="#C44E52", lw=2, ms=6, label="Revenue")
    ax.set_xlabel("Months Since First Purchase")
    ax.set_ylabel("Avg Retention (%)")
    ax.set_title("Customer vs Revenue Retention", fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cohort_cust_vs_rev_retention.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cohort_cust_vs_rev_retention.png")


def plot_winback(wb: pd.DataFrame, df_full: pd.DataFrame, out_dir: str) -> None:
    if wb.empty:
        log.warning("No win-back events found, skipping plot.")
        return

    total = df_full["CustomerID"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Distribution of gap days
    axes[0].hist(wb["AvgGapDays"].clip(upper=365), bins=40,
                 color="#8172B2", edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("Avg Gap (days)")
    axes[0].set_ylabel("# Customers")
    axes[0].set_title(f"Win-Back Gap Distribution\n({len(wb):,} of {total:,} customers re-engaged)",
                      fontweight="bold")
    axes[0].spines[["top", "right"]].set_visible(False)

    # Win-back revenue vs non-winback
    wb_set = set(wb["CustomerID"])
    rev_wb = df_full[df_full["CustomerID"].isin(wb_set)].groupby("CustomerID")["Revenue"].sum()
    rev_no = df_full[~df_full["CustomerID"].isin(wb_set)].groupby("CustomerID")["Revenue"].sum()
    axes[1].boxplot(
        [rev_wb.clip(upper=rev_wb.quantile(0.95)).values,
         rev_no.clip(upper=rev_no.quantile(0.95)).values],
        labels=["Re-engaged", "Never re-engaged"],
        patch_artist=True,
        boxprops=dict(facecolor="#8172B2", alpha=0.7),
        medianprops=dict(color="black", lw=2),
    )
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].set_title("Revenue: Re-engaged vs Non-re-engaged", fontweight="bold")
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.suptitle("Win-Back Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cohort_winback.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cohort_winback.png")


def retention_summary(retention: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for m in [1, 3, 6]:
        if m in retention.columns:
            cols[f"Month{m}_Retention"] = retention[m].dropna() * 100
    return pd.DataFrame(cols).round(1)
