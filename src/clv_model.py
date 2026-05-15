"""
Customer Lifetime Value (CLV) using BG/NBD + Gamma-Gamma models.

BG/NBD  → predicts expected future transactions per customer
Gamma-Gamma → predicts expected average order value for "alive" customers
CLV     = predicted_purchases * predicted_avg_value * margin
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data

from src.logger import get_logger

log = get_logger(__name__)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Convert transaction log into lifetimes summary format (frequency/recency/T)."""
    summary = summary_data_from_transaction_data(
        df,
        customer_id_col="CustomerID",
        datetime_col="InvoiceDate",
        monetary_value_col="Revenue",
        observation_period_end=df["InvoiceDate"].max(),
    )
    log.info("CLV summary: %d customers", len(summary))
    return summary


def fit_bgnbd(summary: pd.DataFrame, penalizer: float = 0.01) -> BetaGeoFitter:
    # retry with increasing penalizer on convergence failure
    for p in [penalizer, 0.1, 0.5, 1.0]:
        try:
            bgf = BetaGeoFitter(penalizer_coef=p)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bgf.fit(summary["frequency"], summary["recency"], summary["T"])
            log.info("BG/NBD fitted (penalizer=%.3f, params: %s)",
                     p, {k: round(v, 4) for k, v in bgf.params_.items()})
            return bgf
        except Exception as e:
            log.warning("BG/NBD convergence failed at penalizer=%.3f — retrying", p)
    raise RuntimeError("BG/NBD failed to converge at all penalizer levels")


def fit_gamma_gamma(summary: pd.DataFrame, penalizer: float = 0.01) -> GammaGammaFitter:
    repeat = summary[summary["frequency"] > 0]
    for p in [penalizer, 0.1, 0.5, 1.0]:
        try:
            ggf = GammaGammaFitter(penalizer_coef=p)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ggf.fit(repeat["frequency"], repeat["monetary_value"])
            log.info("Gamma-Gamma fitted (penalizer=%.3f, params: %s)",
                     p, {k: round(v, 4) for k, v in ggf.params_.items()})
            return ggf
        except Exception as e:
            log.warning("Gamma-Gamma convergence failed at penalizer=%.3f — retrying", p)
    raise RuntimeError("Gamma-Gamma failed to converge at all penalizer levels")


def compute_clv(
    summary: pd.DataFrame,
    bgf: BetaGeoFitter,
    ggf: GammaGammaFitter,
    months: int = 12,
    margin: float = 0.10,
    discount_rate: float = 0.01,
) -> pd.DataFrame:
    summary = summary.copy()

    summary["PredictedPurchases"] = bgf.predict(
        months * 30,
        summary["frequency"],
        summary["recency"],
        summary["T"],
    )
    summary["PAlive"] = bgf.conditional_probability_alive(
        summary["frequency"], summary["recency"], summary["T"]
    )

    repeat = summary[summary["frequency"] > 0].copy()
    repeat["ExpectedAvgValue"] = ggf.conditional_expected_average_profit(
        repeat["frequency"], repeat["monetary_value"]
    )
    summary = summary.join(repeat[["ExpectedAvgValue"]])
    summary["ExpectedAvgValue"] = summary["ExpectedAvgValue"].fillna(summary["monetary_value"])

    summary["CLV"] = (
        ggf.customer_lifetime_value(
            bgf,
            summary["frequency"],
            summary["recency"],
            summary["T"],
            summary["monetary_value"],
            time=months,
            discount_rate=discount_rate,
        )
        * margin
    )

    # CLV tiers
    summary["CLV_Tier"] = pd.qcut(
        summary["CLV"].clip(lower=0),
        q=4,
        labels=["Bronze", "Silver", "Gold", "Platinum"],
        duplicates="drop",
    )

    log.info(
        "CLV computed | median=%.2f  mean=%.2f  max=%.2f",
        summary["CLV"].median(),
        summary["CLV"].mean(),
        summary["CLV"].max(),
    )
    log.info("CLV tier distribution:\n%s", summary["CLV_Tier"].value_counts().to_string())
    return summary.reset_index()


def plot_clv(summary: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # CLV distribution
    clv_pos = summary["CLV"].clip(lower=0, upper=summary["CLV"].quantile(0.99))
    axes[0, 0].hist(clv_pos, bins=60, color="#4C72B0", edgecolor="white", linewidth=0.4)
    axes[0, 0].set_title("CLV Distribution (12-month)", fontweight="bold")
    axes[0, 0].set_xlabel("Predicted CLV ($)")
    axes[0, 0].set_ylabel("# Customers")
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    # P(alive) distribution
    axes[0, 1].hist(summary["PAlive"], bins=40, color="#55A868", edgecolor="white", linewidth=0.4)
    axes[0, 1].set_title("Probability Alive Distribution", fontweight="bold")
    axes[0, 1].set_xlabel("P(Alive)")
    axes[0, 1].set_ylabel("# Customers")
    axes[0, 1].spines[["top", "right"]].set_visible(False)

    # CLV by tier
    if "CLV_Tier" in summary.columns:
        tier_revenue = summary.groupby("CLV_Tier", observed=True)["CLV"].sum().sort_index()
        tier_counts = summary["CLV_Tier"].value_counts().sort_index()
        palette = ["#CD7F32", "#C0C0C0", "#FFD700", "#E5E4E2"]
        axes[1, 0].bar(tier_revenue.index.astype(str), tier_revenue.values, color=palette, edgecolor="white")
        axes[1, 0].set_title("Total Predicted Revenue by CLV Tier", fontweight="bold")
        axes[1, 0].set_xlabel("CLV Tier")
        axes[1, 0].set_ylabel("Total CLV ($)")
        axes[1, 0].spines[["top", "right"]].set_visible(False)
        for i, (v, c) in enumerate(zip(tier_revenue.values, tier_counts.values)):
            axes[1, 0].text(i, v * 1.01, f"${v:,.0f}\n({c} cust.)", ha="center", fontsize=8)

    # Predicted purchases vs frequency
    axes[1, 1].scatter(
        summary["frequency"].clip(upper=50),
        summary["PredictedPurchases"].clip(upper=20),
        alpha=0.3, s=12, color="#C44E52",
    )
    axes[1, 1].set_xlabel("Historical Frequency")
    axes[1, 1].set_ylabel("Predicted Purchases (next 12m)")
    axes[1, 1].set_title("Historical vs Predicted Activity", fontweight="bold")
    axes[1, 1].spines[["top", "right"]].set_visible(False)

    plt.suptitle("Customer Lifetime Value Analysis", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "clv_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved clv_analysis.png")


def save_models(bgf: BetaGeoFitter, ggf: GammaGammaFitter, models_dir: str) -> None:
    # lifetimes models contain unpicklable lambda refs — save params dict instead
    params = {
        "bgnbd_params": dict(bgf.params_),
        "gamma_gamma_params": dict(ggf.params_),
    }
    joblib.dump(params, os.path.join(models_dir, "clv_params.pkl"))
    log.info("Saved clv_params.pkl")
