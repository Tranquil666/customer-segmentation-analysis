"""
Churn prediction — ensemble of XGBoost + LightGBM + Logistic Regression.

Temporal split design
─────────────────────
  observation window : all purchases before  (max_date - CHURN_DAYS)
  outcome window     : did the customer buy  during the last CHURN_DAYS?

Features include time-decay weighted RFM, purchase seasonality, and
product diversity metrics.  Threshold is auto-tuned via Youden's J.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    ConfusionMatrixDisplay,
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.logger import get_logger

log = get_logger(__name__)

CHURN_DAYS = 90


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    max_date = df["InvoiceDate"].max()
    cutoff = max_date - pd.Timedelta(days=CHURN_DAYS)

    obs = df[df["InvoiceDate"] <= cutoff].copy()
    outcome = df[df["InvoiceDate"] > cutoff]

    # ── basic aggregations ───────────────────────────────────────
    agg = (
        obs.groupby("CustomerID")
        .agg(
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
            AvgOrderValue=("Revenue", "mean"),
            StdOrderValue=("Revenue", "std"),
            TotalItems=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique"),
            UniqueCountries=("Country", "nunique"),
            FirstPurchase=("InvoiceDate", "min"),
            LastPurchase=("InvoiceDate", "max"),
        )
        .reset_index()
    )

    agg["Recency"] = (cutoff - agg["LastPurchase"]).dt.days
    agg["CustomerAge"] = (cutoff - agg["FirstPurchase"]).dt.days
    agg["DaysBetweenFirstLast"] = (agg["LastPurchase"] - agg["FirstPurchase"]).dt.days
    agg["PurchaseVelocity"] = agg["Frequency"] / (agg["CustomerAge"] + 1)
    agg["AvgDaysBetweenOrders"] = agg["DaysBetweenFirstLast"] / (agg["Frequency"] + 1e-9)
    agg["StdOrderValue"] = agg["StdOrderValue"].fillna(0)
    agg["RevenuePerItem"] = agg["Monetary"] / (agg["TotalItems"] + 1e-9)

    # ── time-decay weighted spend (half-life = 90 days) ──────────
    half_life = 90.0

    def decay_spend(group):
        days_ago = (cutoff - group["InvoiceDate"]).dt.days
        weights = np.exp(-np.log(2) * days_ago / half_life)
        return (group["Revenue"] * weights).sum()

    decay = obs.groupby("CustomerID").apply(decay_spend, include_groups=False).rename("DecaySpend")
    agg = agg.join(decay, on="CustomerID")

    # ── purchase seasonality (weekday + hour entropy) ────────────
    obs["Weekday"] = obs["InvoiceDate"].dt.dayofweek
    obs["Month"] = obs["InvoiceDate"].dt.month

    def entropy(series):
        p = series.value_counts(normalize=True)
        return -(p * np.log(p + 1e-9)).sum()

    weekday_ent = obs.groupby("CustomerID")["Weekday"].apply(entropy).rename("WeekdayEntropy")
    month_ent = obs.groupby("CustomerID")["Month"].apply(entropy).rename("MonthEntropy")
    agg = agg.join(weekday_ent, on="CustomerID").join(month_ent, on="CustomerID")

    # ── trend: revenue last 30d vs prior ────────────────────────
    last30 = obs[obs["InvoiceDate"] >= cutoff - pd.Timedelta(days=30)]
    rev_last30 = last30.groupby("CustomerID")["Revenue"].sum().rename("RevLast30d")
    agg = agg.join(rev_last30, on="CustomerID")
    agg["RevLast30d"] = agg["RevLast30d"].fillna(0)
    agg["RevTrend"] = agg["RevLast30d"] / (agg["Monetary"] + 1e-9)

    agg = agg.drop(columns=["FirstPurchase", "LastPurchase"])

    # ── churn label ──────────────────────────────────────────────
    buyers_in_outcome = set(outcome["CustomerID"].unique())
    agg["Churned"] = (~agg["CustomerID"].isin(buyers_in_outcome)).astype(int)

    log.info("Observation window: up to %s", cutoff.date())
    log.info("Outcome window: %s → %s (%dd)", cutoff.date(), max_date.date(), CHURN_DAYS)
    log.info("Churn rate: %.1f%%  (%d / %d)", agg["Churned"].mean() * 100,
             agg["Churned"].sum(), len(agg))
    return agg


FEATURE_COLS = [
    "Recency", "Frequency", "Monetary", "AvgOrderValue", "StdOrderValue",
    "TotalItems", "UniqueProducts", "UniqueCountries",
    "CustomerAge", "DaysBetweenFirstLast", "PurchaseVelocity",
    "AvgDaysBetweenOrders", "RevenuePerItem", "DecaySpend",
    "WeekdayEntropy", "MonthEntropy", "RevLast30d", "RevTrend",
]


def train(features: pd.DataFrame, out_dir: str, threshold: str | float = "auto") -> dict:
    X = features[FEATURE_COLS]
    y = features["Churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    log.info("After SMOTE — train: %d samples (balanced)", len(X_res))

    # ── base models ──────────────────────────────────────────────
    xgb = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    lgbm = LGBMClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    scaler = StandardScaler()
    X_res_scaled = scaler.fit_transform(X_res)
    X_test_scaled = scaler.transform(X_test)

    lr = CalibratedClassifierCV(
        LogisticRegression(max_iter=1000, C=0.1, random_state=42),
        cv=3,
    )

    # ── cross-validation ─────────────────────────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, clf, Xtr in [("XGBoost", xgb, X_res), ("LightGBM", lgbm, X_res), ("LogReg", lr, X_res_scaled)]:
        scores = cross_val_score(clf, Xtr, y_res, cv=cv, scoring="roc_auc")
        log.info("%s CV ROC-AUC: %.4f ± %.4f", name, scores.mean(), scores.std())

    # ── fit base models ──────────────────────────────────────────
    xgb.fit(X_res, y_res, eval_set=[(X_test, y_test)], verbose=False)
    lgbm.fit(X_res, y_res, eval_set=[(X_test, y_test)])
    lr.fit(X_res_scaled, y_res)

    # ── ensemble: average probabilities ─────────────────────────
    prob_xgb = xgb.predict_proba(X_test)[:, 1]
    prob_lgbm = lgbm.predict_proba(X_test)[:, 1]
    prob_lr = lr.predict_proba(X_test_scaled)[:, 1]
    ensemble_prob = (prob_xgb + prob_lgbm + prob_lr) / 3.0

    auc = roc_auc_score(y_test, ensemble_prob)
    ap = average_precision_score(y_test, ensemble_prob)
    log.info("Ensemble Test ROC-AUC: %.4f  |  Avg Precision: %.4f", auc, ap)

    # ── threshold tuning ─────────────────────────────────────────
    if threshold == "auto":
        opt_thresh = _youden_threshold(y_test, ensemble_prob)
        log.info("Youden's J optimal threshold: %.3f", opt_thresh)
    else:
        opt_thresh = float(threshold)
        log.info("Using fixed threshold: %.3f", opt_thresh)

    y_pred = (ensemble_prob >= opt_thresh).astype(int)
    log.info("\n%s", classification_report(y_test, y_pred, target_names=["Active", "Churned"]))

    # ── persist ──────────────────────────────────────────────────
    models = {"xgb": xgb, "lgbm": lgbm, "lr": lr, "scaler": scaler,
              "threshold": opt_thresh, "feature_cols": FEATURE_COLS}
    joblib.dump(models, os.path.join(out_dir, "..", "models", "churn_ensemble.pkl"))
    log.info("Saved churn_ensemble.pkl")

    _plot_evaluation(ensemble_prob, prob_xgb, prob_lgbm, prob_lr,
                     y_test, auc, ap, opt_thresh, out_dir)
    _plot_feature_importance(xgb, lgbm, out_dir)
    _plot_risk_tiers(ensemble_prob, features, X, scaler, models, out_dir)

    return models


def predict_proba(features: pd.DataFrame, models: dict) -> np.ndarray:
    X = features[models["feature_cols"]]
    X_sc = models["scaler"].transform(X)
    p1 = models["xgb"].predict_proba(X)[:, 1]
    p2 = models["lgbm"].predict_proba(X)[:, 1]
    p3 = models["lr"].predict_proba(X_sc)[:, 1]
    return (p1 + p2 + p3) / 3.0


def _youden_threshold(y_true, y_prob) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


def _plot_evaluation(ens_prob, prob_xgb, prob_lgbm, prob_lr,
                     y_test, auc, ap, threshold, out_dir) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # ROC — individual + ensemble
    ax = axes[0, 0]
    for prob, name, color in [
        (prob_xgb, "XGBoost", "#4C72B0"),
        (prob_lgbm, "LightGBM", "#55A868"),
        (prob_lr, "LogReg", "#DD8452"),
        (ens_prob, "Ensemble", "#C44E52"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        a = roc_auc_score(y_test, prob)
        lw = 2.5 if name == "Ensemble" else 1.4
        ax.plot(fpr, tpr, lw=lw, color=color, label=f"{name} ({a:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curves", fontweight="bold"); ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    # PR curve
    ax = axes[0, 1]
    prec, rec, _ = precision_recall_curve(y_test, ens_prob)
    ax.plot(rec, prec, color="#C44E52", lw=2, label=f"Ensemble AP={ap:.3f}")
    ax.axhline(y_test.mean(), color="gray", ls="--", label="Baseline")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall", fontweight="bold"); ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Calibration
    ax = axes[0, 2]
    frac_pos, mean_pred = calibration_curve(y_test, ens_prob, n_bins=10)
    ax.plot(mean_pred, frac_pos, "s-", color="#4C72B0", lw=2, label="Ensemble")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    ax.set_xlabel("Mean Predicted Prob"); ax.set_ylabel("Fraction Positives")
    ax.set_title("Calibration Curve", fontweight="bold"); ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Confusion matrix at optimal threshold
    y_pred = (ens_prob >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Active", "Churned"],
        cmap="Blues", ax=axes[1, 0], colorbar=False,
    )
    axes[1, 0].set_title(f"Confusion Matrix (thresh={threshold:.2f})", fontweight="bold")

    # Score distributions
    ax = axes[1, 1]
    for label, name, color in [(0, "Active", "#55A868"), (1, "Churned", "#C44E52")]:
        ax.hist(ens_prob[y_test == label], bins=40, alpha=0.6, density=True,
                label=name, color=color, edgecolor="white")
    ax.axvline(threshold, color="black", ls="--", label=f"Threshold={threshold:.2f}")
    ax.set_xlabel("Churn Probability"); ax.set_ylabel("Density")
    ax.set_title("Score Distribution", fontweight="bold"); ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # Youden's J vs threshold
    ax = axes[1, 2]
    fpr_c, tpr_c, thresh_c = roc_curve(y_test, ens_prob)
    j_scores = tpr_c - fpr_c
    ax.plot(thresh_c, j_scores[:-1] if len(thresh_c) == len(j_scores) - 1 else j_scores,
            color="#8172B2", lw=2)
    ax.axvline(threshold, color="black", ls="--", label=f"Optimal={threshold:.2f}")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Youden's J")
    ax.set_title("Threshold Optimisation", fontweight="bold"); ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Churn Ensemble — Model Evaluation", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "churn_evaluation.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved churn_evaluation.png")


def _plot_feature_importance(xgb: XGBClassifier, lgbm: LGBMClassifier, out_dir: str) -> None:
    xgb_imp = pd.Series(xgb.feature_importances_, index=FEATURE_COLS)
    lgbm_imp = pd.Series(lgbm.feature_importances_, index=FEATURE_COLS)
    avg_imp = ((xgb_imp / xgb_imp.sum()) + (lgbm_imp / lgbm_imp.sum())) / 2
    avg_imp = avg_imp.sort_values()

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, imp, title, color in [
        (axes[0], xgb_imp.sort_values(), "XGBoost", "#4C72B0"),
        (axes[1], lgbm_imp.sort_values(), "LightGBM", "#55A868"),
        (axes[2], avg_imp, "Ensemble Average", "#C44E52"),
    ]:
        imp.plot.barh(ax=ax, color=color, edgecolor="white", alpha=0.85)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Importance")
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Feature Importance — Churn Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "churn_feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved churn_feature_importance.png")


def _plot_risk_tiers(ens_prob_test, features, X_full, scaler, models, out_dir) -> None:
    full_probs = predict_proba(features, models)
    feat = features.copy()
    feat["ChurnProbability"] = full_probs

    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels_t = ["Very Low", "Low", "Medium", "High", "Very High"]
    feat["RiskTier"] = pd.cut(feat["ChurnProbability"], bins=bins, labels=labels_t)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = ["#55A868", "#8DD3C7", "#FFED6F", "#FC8D59", "#C44E52"]

    tier_counts = feat["RiskTier"].value_counts().sort_index()
    axes[0].bar(tier_counts.index.astype(str), tier_counts.values, color=palette, edgecolor="white")
    axes[0].set_title("Customers by Churn Risk Tier", fontweight="bold")
    axes[0].set_xlabel("Risk Tier"); axes[0].set_ylabel("# Customers")
    axes[0].spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(tier_counts.values):
        axes[0].text(i, v + 3, str(v), ha="center", fontsize=9)

    # Monetary by tier
    tier_rev = feat.groupby("RiskTier", observed=True)["Monetary"].sum()
    axes[1].bar(tier_rev.index.astype(str), tier_rev.values, color=palette, edgecolor="white")
    axes[1].set_title("At-Risk Revenue by Tier", fontweight="bold")
    axes[1].set_xlabel("Risk Tier"); axes[1].set_ylabel("Total Historical Revenue ($)")
    axes[1].spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(tier_rev.values):
        axes[1].text(i, v * 1.01, f"${v:,.0f}", ha="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "churn_risk_tiers.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved churn_risk_tiers.png")
