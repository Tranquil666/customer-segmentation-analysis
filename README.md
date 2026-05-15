# Customer Segmentation & Retention Analysis

An end-to-end ML pipeline for customer analytics using the UCI Online Retail dataset.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-segmentation-analysis-kmjpstfxwgbbynpsn8vwhr.streamlit.app)

**Live links:**
- 🎛️ **Dashboard:** [customer-segmentation-analysis-kmjpstfxwgbbynpsn8vwhr.streamlit.app](https://customer-segmentation-analysis-kmjpstfxwgbbynpsn8vwhr.streamlit.app)
- 📊 **Report:** [customer-segmentation-analysis-mu.vercel.app](https://customer-segmentation-analysis-mu.vercel.app)

---

## What's inside

| Module | Technique | Output |
|---|---|---|
| `src/rfm_analysis.py` | RFM scoring + rule-based segments | 10 named segments, 3 plots |
| `src/clustering.py` | K-Means / GMM + PCA + silhouette | Optimal k, radar chart, box plots |
| `src/clv_model.py` | BG/NBD + Gamma-Gamma | 12-month CLV, Bronze→Platinum tiers |
| `src/cohort_analysis.py` | Customer + revenue cohort retention | Heatmaps, retention curves, win-back |
| `src/churn_model.py` | XGBoost + LightGBM + LogReg ensemble | ROC-AUC 0.71, Youden's J threshold |
| `src/survival_analysis.py` | Kaplan-Meier + Cox PH | Survival curves, hazard ratios |
| `src/recommendations.py` | Rule-based engine | Per-customer action + priority + channel |
| `src/report.py` | Self-contained HTML report | All 21 charts embedded |

## Quick start

```bash
cd customer_segmentation

# install full pipeline dependencies
pip install -r requirements_pipeline.txt

# run full pipeline (downloads ~23 MB dataset on first run)
python main.py

# subsequent runs use cached data
python main.py --skip-download

# options
python main.py --skip-download --k 4              # force cluster count
python main.py --skip-download --method gmm       # use GMM instead of K-Means
python main.py --skip-download --churn-days 60    # change churn window

# run the Streamlit dashboard locally
pip install -r requirements.txt
streamlit run app.py

# run tests
pytest tests/ -v
```

## Output

```
outputs/
├── figures/          (21 PNG charts)
├── models/           (7 .pkl files)
├── reports/
│   └── customer_analysis_report.html
├── rfm_segments.csv
├── clv_summary.csv
├── churn_features.csv
├── cohort_matrix.csv
├── retention_rates.csv
├── revenue_retention_rates.csv
├── winback.csv
└── recommendations.csv
```

## Dataset

UCI Online Retail — 541,909 transactions, Dec 2010 – Dec 2011, UK online gift retailer.
Auto-downloaded on first run via `src/data_loader.py`.

## Pipeline stages

### 1. Data cleaning
- Remove cancelled orders (InvoiceNo starting with `C`)
- Drop rows without a CustomerID
- Filter to positive Quantity and UnitPrice

### 2. RFM Segmentation
Scores each customer 1–5 on Recency, Frequency, and Monetary value. Maps score combinations to 10 named segments: Champions, Loyal Customers, At Risk, etc.

### 3. Customer Lifetime Value (BG/NBD + Gamma-Gamma)
BG/NBD predicts expected future transactions; Gamma-Gamma predicts average order value. Combined to produce a 12-month CLV estimate and tier each customer Bronze → Platinum.

### 4. K-Means / GMM Clustering
Log-transforms skewed RFM + CLV features, runs elbow + silhouette to auto-select k, then clusters. PCA projection, radar chart, and box plots profile each cluster.

### 5. Cohort Retention
Tracks customer count and revenue returning each month by acquisition cohort. Separate heatmaps for customer vs. revenue retention, plus win-back analysis.

### 6. Churn Prediction (Ensemble)
Temporal train/test split (observation window → outcome window) eliminates leakage. 18 behavioural features including time-decay spend and purchase entropy. XGBoost + LightGBM + Logistic Regression averaged; threshold tuned via Youden's J.

### 7. Survival Analysis
Kaplan-Meier survival curves by RFM segment. Cox PH model quantifies feature hazard ratios (Recency: 3.19×, Frequency: 0.70×).

### 8. Recommendations Engine
Rule-based engine assigns each customer an action, priority (1–5), and channel based on their segment, CLV tier, and churn probability. Exported to `outputs/recommendations.csv`.
