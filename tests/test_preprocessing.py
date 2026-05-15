"""Unit tests for preprocessing.py."""

import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessing import clean, invoice_level


def _make_df(**overrides):
    base = {
        "InvoiceNo": ["536365", "536366", "C536367", "536368", "536369"],
        "StockCode": ["85123A", "71053", "85123A", "84406B", "22752"],
        "Description": ["WHITE HANGING HEART", "WHITE METAL LANTERN",
                         "WHITE HANGING HEART", "CREAM CUPID HEARTS", "SET 7 BABUSHKA"],
        "Quantity": [6, 6, -1, 8, 2],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01", "2010-12-01", "2010-12-02",
            "2010-12-03", "2010-12-04",
        ]),
        "UnitPrice": [2.55, 3.39, 2.55, 2.75, 7.65],
        "CustomerID": ["17850", "17851", "17850", None, "17852"],
        "Country": ["UK"] * 5,
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_removes_cancellations():
    df = clean(_make_df())
    assert not df["InvoiceNo"].astype(str).str.startswith("C").any()


def test_drops_null_customer():
    df = clean(_make_df())
    assert df["CustomerID"].notna().all()


def test_drops_non_positive_quantity():
    df = clean(_make_df())
    assert (df["Quantity"] > 0).all()


def test_revenue_column_created():
    df = clean(_make_df())
    assert "Revenue" in df.columns
    assert (df["Revenue"] > 0).all()


def test_revenue_calculation():
    df = clean(_make_df())
    row = df.iloc[0]
    assert abs(row["Revenue"] - row["Quantity"] * row["UnitPrice"]) < 1e-6


def test_invoice_date_parsed():
    df = clean(_make_df())
    assert pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"])


def test_empty_dataframe_returns_empty():
    empty = pd.DataFrame(columns=_make_df().columns)
    result = clean(empty)
    assert len(result) == 0


def test_invoice_level_aggregation():
    df = clean(_make_df())
    inv = invoice_level(df)
    assert "InvoiceNo" in inv.columns
    assert "Revenue" in inv.columns
    # each InvoiceNo appears once
    assert inv["InvoiceNo"].nunique() == len(inv)
