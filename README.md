# Customer Segmentation & Retention Analysis

An end-to-end ML pipeline for customer analytics using the UCI Online Retail dataset.

## What's inside

| Module | Technique | Output |
|---|---|---|
| `src/rfm_analysis.py` | RFM scoring + rule-based segments | 10 named segments, 3 plots |
| `src/clustering.py` | K-Means + PCA + silhouette analysis | Optimal k, radar chart, box plots |
| `src/cohort_analysis.py` | Monthly cohort retention | Heatmap, retention curves |
| `src/churn_model.py` | XGBoost + SMOTE | ROC-AUC, calibration, risk tiers |
| `src/report.py` | Self-contained HTML report | All charts embedded |

## Quick start

```bash
cd customer_segmentation

# install dependencies
pip install -r requirements.txt

# run full pipeline (downloads ~23 MB dataset on first run)
python main.py

# subsequent runs use cached data
python main.py --skip-download

# force a specific number of clusters
python main.py --skip-download --k 4

# change churn window (default = 90 days)
python main.py --skip-download --churn-days 60
```

## Output

```
outputs/
├── figures/
│   ├── rfm_distributions.png
│   ├── rfm_segments.png
│   ├── rfm_heatmap.png
│   ├── cluster_elbow_silhouette.png
│   ├── cluster_pca.png
│   ├── cluster_radar.png
│   ├── cluster_boxplots.png
│   ├── cluster_silhouette.png
│   ├── cohort_retention_heatmap.png
│   ├── cohort_retention_curves.png
│   ├── cohort_avg_retention.png
│   ├── churn_evaluation.png
│   ├── churn_feature_importance.png
│   └── churn_risk_tiers.png
├── models/
│   ├── kmeans.pkl
│   ├── scaler.pkl
│   └── churn_model.pkl
├── reports/
│   └── customer_analysis_report.html   ← open this in a browser
├── rfm_segments.csv
├── cohort_matrix.csv
├── retention_rates.csv
└── churn_features.csv
```

## Dataset

UCI Online Retail — 541,909 transactions, Dec 2010 – Dec 2011, UK online gift retailer.

## Pipeline stages

### 1. Data cleaning
- Remove cancelled orders (InvoiceNo starting with `C`)
- Drop rows without a CustomerID
- Filter to positive Quantity and UnitPrice
- Compute line-level Revenue

### 2. RFM Segmentation
Scores each customer 1–5 on Recency, Frequency, and Monetary value. Maps score combinations to 10 named segments: Champions, Loyal Customers, At Risk, etc.

### 3. K-Means Clustering
Scales RFM features, runs elbow + silhouette analysis to auto-select optimal k, then fits K-Means. Visualises clusters in PCA space and profiles each cluster with radar and box plots.

### 4. Cohort Retention
Groups customers by their first-purchase month and tracks what fraction return each subsequent month. Produces a full heatmap and average retention curves.

### 5. Churn Prediction
Defines churn as no purchase in the last 90 days. Engineers 13 behavioural features, balances classes with SMOTE, trains XGBoost, and evaluates with ROC-AUC, precision-recall, calibration, and per-risk-tier breakdowns.
