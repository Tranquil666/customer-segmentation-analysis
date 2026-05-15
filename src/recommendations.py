"""
Actionable recommendations engine.

Produces a per-customer CSV with:
  CustomerID | RFM_Segment | Cluster | CLV_Tier | ChurnRisk | ChurnProbability
  | RecommendedAction | Priority | ExpectedCLV
"""

import pandas as pd
import numpy as np
import os

from src.logger import get_logger

log = get_logger(__name__)

# ── Action rules (priority order) ────────────────────────────────────────────
# Each rule: (condition_fn, action, priority, channel)
# priority: 1 = highest

_RULES = [
    # Cannot lose them — high value, going quiet
    (
        lambda r: (r["Segment"] == "Cannot Lose Them") | (
            (r["CLV_Tier"].isin(["Gold", "Platinum"])) & (r["ChurnProbability"] >= 0.6)
        ),
        "Re-engagement: personalised win-back offer + account manager outreach",
        1,
        "Email + Phone",
    ),
    # Champions — keep delighted
    (
        lambda r: (r["Segment"] == "Champions") & (r["ChurnProbability"] < 0.4),
        "Loyalty reward: early access / VIP tier upgrade",
        2,
        "Email",
    ),
    # High churn risk, any segment
    (
        lambda r: r["ChurnProbability"] >= 0.7,
        "Urgent win-back: time-limited discount coupon",
        1,
        "Email + SMS",
    ),
    # At risk
    (
        lambda r: r["Segment"].isin(["At Risk", "Need Attention"]) | (
            (r["ChurnProbability"] >= 0.5) & (r["ChurnProbability"] < 0.7)
        ),
        "Re-activation: 'We miss you' campaign with personalised recommendations",
        2,
        "Email",
    ),
    # Loyal but not champion — upsell
    (
        lambda r: r["Segment"].isin(["Loyal Customers", "Potential Loyalists"])
                  & (r["ChurnProbability"] < 0.4),
        "Upsell: cross-category bundle offer",
        3,
        "Email",
    ),
    # New customers — onboarding
    (
        lambda r: r["Segment"] == "New Customers",
        "Onboarding: welcome series + first-repeat purchase incentive",
        3,
        "Email",
    ),
    # Promising
    (
        lambda r: r["Segment"] == "Promising",
        "Nurture: product discovery content + second-purchase coupon",
        3,
        "Email",
    ),
    # About to sleep / Lost — light touch
    (
        lambda r: r["Segment"].isin(["About to Sleep", "Lost"]) & (r["CLV_Tier"] == "Bronze"),
        "Low-cost re-engagement: newsletter resubscribe prompt",
        5,
        "Email",
    ),
    # High CLV, low churn — retention programme
    (
        lambda r: r["CLV_Tier"].isin(["Gold", "Platinum"]) & (r["ChurnProbability"] < 0.3),
        "Retention: loyalty points programme enrolment",
        2,
        "Email",
    ),
]

_DEFAULT_ACTION = ("Monitor: standard communications", 4, "Email")


def build(
    rfm: pd.DataFrame,
    churn_features: pd.DataFrame,
    clv_summary: pd.DataFrame,
    churn_probs: np.ndarray,
) -> pd.DataFrame:
    """
    Merge all signals and apply rule-based action assignment.
    """
    df = rfm[["CustomerID", "Segment", "RFM_Score", "RFM_Total",
              "Recency", "Frequency", "Monetary"]].copy()

    # Attach CLV tier
    if clv_summary is not None and "CLV_Tier" in clv_summary.columns:
        clv_cols = clv_summary[["CustomerID", "CLV", "CLV_Tier", "PAlive"]].copy()
        df = df.merge(clv_cols, on="CustomerID", how="left")
        df["CLV"] = df["CLV"].fillna(0)
        df["CLV_Tier"] = df["CLV_Tier"].cat.add_categories(["Unknown"]).fillna("Unknown") \
            if hasattr(df["CLV_Tier"], "cat") else df["CLV_Tier"].fillna("Unknown")
        df["PAlive"] = df["PAlive"].fillna(0.5)
    else:
        df["CLV"] = 0.0
        df["CLV_Tier"] = "Unknown"
        df["PAlive"] = 0.5

    # Attach cluster
    if "Cluster" in rfm.columns:
        df["Cluster"] = rfm["Cluster"].values

    # Attach churn probability
    churn_map = churn_features[["CustomerID"]].copy()
    churn_map["ChurnProbability"] = churn_probs
    df = df.merge(churn_map, on="CustomerID", how="left")
    df["ChurnProbability"] = df["ChurnProbability"].fillna(0.5)
    df["ChurnRisk"] = pd.cut(
        df["ChurnProbability"],
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=["Very Low", "Low", "Medium", "High", "Very High"],
    )

    # Apply rules
    df["RecommendedAction"] = _DEFAULT_ACTION[0]
    df["Priority"] = _DEFAULT_ACTION[1]
    df["Channel"] = _DEFAULT_ACTION[2]

    # Apply in reverse priority so highest-priority rules overwrite last
    for condition_fn, action, priority, channel in reversed(_RULES):
        try:
            mask = condition_fn(df)
            df.loc[mask, "RecommendedAction"] = action
            df.loc[mask, "Priority"] = priority
            df.loc[mask, "Channel"] = channel
        except Exception:
            pass

    df = df.sort_values(["Priority", "ChurnProbability"], ascending=[True, False])

    log.info("Recommendations generated for %d customers", len(df))
    log.info(
        "Action distribution:\n%s",
        df["RecommendedAction"].value_counts().to_string(),
    )
    return df


def save(recs: pd.DataFrame, out_dir: str) -> str:
    path = os.path.join(out_dir, "recommendations.csv")
    recs.to_csv(path, index=False)
    log.info("Saved %s (%d rows)", path, len(recs))
    return path


def plot_recommendations(recs: pd.DataFrame, out_dir: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Priority breakdown
    pri_counts = recs["Priority"].value_counts().sort_index()
    palette = ["#C44E52", "#FC8D59", "#FFED6F", "#8DD3C7", "#55A868"][:len(pri_counts)]
    axes[0].bar([f"P{p}" for p in pri_counts.index], pri_counts.values,
                color=palette, edgecolor="white")
    axes[0].set_title("Customers by Action Priority", fontweight="bold")
    axes[0].set_xlabel("Priority (1 = most urgent)")
    axes[0].set_ylabel("# Customers")
    axes[0].spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(pri_counts.values):
        axes[0].text(i, v + 3, str(v), ha="center", fontsize=9)

    # Revenue at stake by priority
    rev_at_risk = recs.groupby("Priority")["Monetary"].sum().sort_index()
    axes[1].bar([f"P{p}" for p in rev_at_risk.index], rev_at_risk.values,
                color=palette, edgecolor="white")
    axes[1].set_title("Historical Revenue at Stake by Priority", fontweight="bold")
    axes[1].set_xlabel("Priority")
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(rev_at_risk.values):
        axes[1].text(i, v * 1.01, f"${v:,.0f}", ha="center", fontsize=8)

    plt.suptitle("Actionable Recommendations Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "recommendations_summary.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved recommendations_summary.png")
