"""Unit tests for rfm_analysis.py."""

import pandas as pd
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.rfm_analysis import compute_rfm, _assign_segment


def _make_clean_df():
    """Minimal transaction dataframe that has already been cleaned."""
    rows = []
    customers = [f"C{i:04d}" for i in range(1, 21)]
    base = pd.Timestamp("2011-12-01")
    rng = np.random.default_rng(42)
    for i, cust in enumerate(customers):
        n_orders = rng.integers(1, 10)
        for j in range(n_orders):
            rows.append({
                "InvoiceNo": f"INV{i:03d}{j:02d}",
                "CustomerID": cust,
                "InvoiceDate": base - pd.Timedelta(days=int(rng.integers(0, 365))),
                "Revenue": float(rng.uniform(10, 500)),
                "Quantity": int(rng.integers(1, 20)),
                "StockCode": f"P{rng.integers(100, 200)}",
                "Country": "UK",
            })
    return pd.DataFrame(rows)


def test_rfm_one_row_per_customer():
    df = _make_clean_df()
    rfm = compute_rfm(df)
    assert rfm["CustomerID"].nunique() == len(rfm)


def test_rfm_no_nulls():
    df = _make_clean_df()
    rfm = compute_rfm(df)
    assert rfm[["Recency", "Frequency", "Monetary", "RFM_Score", "Segment"]].notna().all().all()


def test_recency_non_negative():
    df = _make_clean_df()
    rfm = compute_rfm(df)
    assert (rfm["Recency"] >= 0).all()


def test_frequency_positive():
    df = _make_clean_df()
    rfm = compute_rfm(df)
    assert (rfm["Frequency"] >= 1).all()


def test_monetary_positive():
    df = _make_clean_df()
    rfm = compute_rfm(df)
    assert (rfm["Monetary"] > 0).all()


def test_rfm_score_length():
    df = _make_clean_df()
    rfm = compute_rfm(df)
    assert rfm["RFM_Score"].str.len().eq(3).all()


def test_segment_champions():
    # A customer with top scores should be a champion
    assert _assign_segment("555") == "Champions"
    assert _assign_segment("554") == "Champions"


def test_segment_lost():
    assert _assign_segment("111") == "Lost"


def test_custom_snapshot():
    df = _make_clean_df()
    snapshot = pd.Timestamp("2012-01-15")
    rfm = compute_rfm(df, snapshot_date=snapshot)
    max_last = df.groupby("CustomerID")["InvoiceDate"].max().max()
    expected_min_recency = (snapshot - max_last).days
    assert rfm["Recency"].min() >= expected_min_recency - 1  # small tolerance
