"""Unit tests for churn_model.py — feature engineering."""

import pandas as pd
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import churn_model


def _make_transactions(n_customers=50, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2011-12-09")
    for i in range(n_customers):
        cid = f"CUST{i:04d}"
        n = rng.integers(2, 15)
        for j in range(n):
            rows.append({
                "InvoiceNo": f"INV{i:03d}{j:03d}",
                "CustomerID": cid,
                "InvoiceDate": base - pd.Timedelta(days=int(rng.integers(0, 400))),
                "Revenue": float(rng.uniform(5, 300)),
                "Quantity": int(rng.integers(1, 10)),
                "StockCode": f"P{rng.integers(100, 200)}",
                "Country": rng.choice(["UK", "France", "Germany"]),
            })
    return pd.DataFrame(rows)


def test_build_features_has_label():
    df = _make_transactions()
    features = churn_model.build_features(df)
    assert "Churned" in features.columns
    assert features["Churned"].isin([0, 1]).all()


def test_build_features_no_leakage():
    """Recency should be relative to cutoff, NOT to max_date."""
    df = _make_transactions()
    features = churn_model.build_features(df)
    max_date = df["InvoiceDate"].max()
    cutoff = max_date - pd.Timedelta(days=churn_model.CHURN_DAYS)
    # All customers in features had their last purchase <= cutoff,
    # so their recency is measured from cutoff
    # The label is based on activity AFTER cutoff
    assert "Recency" in features.columns
    # Recency should NOT directly encode churn label
    # (if it did, correlation would be 1.0)
    corr = features["Recency"].corr(features["Churned"])
    assert abs(corr) < 0.99, f"Recency-Churn correlation too high: {corr:.3f}"


def test_feature_columns_present():
    df = _make_transactions()
    features = churn_model.build_features(df)
    for col in churn_model.FEATURE_COLS:
        assert col in features.columns, f"Missing feature: {col}"


def test_no_nulls_in_features():
    df = _make_transactions()
    features = churn_model.build_features(df)
    assert features[churn_model.FEATURE_COLS].notna().all().all()


def test_decay_spend_non_negative():
    df = _make_transactions()
    features = churn_model.build_features(df)
    assert (features["DecaySpend"] >= 0).all()


def test_churn_rate_reasonable():
    df = _make_transactions()
    features = churn_model.build_features(df)
    rate = features["Churned"].mean()
    assert 0.05 < rate < 0.95, f"Churn rate unreasonable: {rate:.2f}"
