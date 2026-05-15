"""Download and load the UCI Online Retail dataset."""

import os
import requests
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
LOCAL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "online_retail.xlsx")


def download_data(force: bool = False) -> str:
    path = os.path.abspath(LOCAL_PATH)
    if os.path.exists(path) and not force:
        print(f"[data] Using cached dataset at {path}")
        return path

    print("[data] Downloading UCI Online Retail dataset (~23 MB)...")
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()
    with open(path, "wb") as f:
        f.write(response.content)
    print(f"[data] Saved to {path}")
    return path


def load_raw(force_download: bool = False) -> pd.DataFrame:
    path = download_data(force=force_download)
    df = pd.read_excel(path, engine="openpyxl", dtype={"CustomerID": str})
    print(f"[data] Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df
