"""Clean and prepare the Online Retail dataset."""

import pandas as pd


def clean(df: pd.DataFrame) -> pd.DataFrame:
    print(f"[preprocess] Raw rows: {len(df):,}")

    # drop rows without a customer
    df = df.dropna(subset=["CustomerID"])

    # remove cancellations (InvoiceNo starts with 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # keep only positive quantities and prices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # parse dates
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # revenue per line
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    # tidy customer id
    df["CustomerID"] = df["CustomerID"].astype(str).str.strip()

    print(f"[preprocess] Clean rows: {len(df):,}")
    print(f"[preprocess] Date range: {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
    print(f"[preprocess] Unique customers: {df['CustomerID'].nunique():,}")
    return df.reset_index(drop=True)


def invoice_level(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to one row per invoice."""
    return (
        df.groupby(["InvoiceNo", "CustomerID", "InvoiceDate", "Country"])
        .agg(Items=("Quantity", "sum"), Revenue=("Revenue", "sum"))
        .reset_index()
    )
