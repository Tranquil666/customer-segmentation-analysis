"""Generate a consolidated HTML report from all analysis outputs."""

import os
import base64
from datetime import datetime

from src.logger import get_logger

log = get_logger(__name__)


def _img(path: str, caption: str = "") -> str:
    if not os.path.exists(path):
        return f'<p class="missing">Chart not found: {os.path.basename(path)}</p>'
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    cap = f'<p class="caption">{caption}</p>' if caption else ""
    return (f'<figure>'
            f'<img src="data:image/png;base64,{data}">{cap}'
            f'</figure>')


def _section(title: str, number: str, *content: str) -> str:
    body = "\n".join(content)
    return f"""
    <section>
      <h2><span class="num">{number}</span>{title}</h2>
      {body}
    </section>"""


def _grid(*cards: str) -> str:
    inner = "\n".join(f'<div class="card">{c}</div>' for c in cards)
    return f'<div class="grid">{inner}</div>'


def _wide(*cards: str) -> str:
    inner = "\n".join(f'<div class="card wide">{c}</div>' for c in cards)
    return f'<div class="grid">{inner}</div>'


def _table(df, max_rows: int = 12) -> str:
    if df is None or df.empty:
        return ""
    subset = df.head(max_rows)
    header = "".join(f"<th>{c}</th>" for c in subset.columns)
    rows = ""
    for _, row in subset.iterrows():
        cells = "".join(f"<td>{v}</td>" for v in row)
        rows += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>"


CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f0f2f5; color: #212529; }
.container { max-width: 1200px; margin: 0 auto; padding: 40px 24px; }
header { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
         color: #fff; padding: 40px 24px; }
header h1 { font-size: 2rem; font-weight: 700; }
header p { opacity: .75; margin-top: 6px; }
nav { background: #16213e; padding: 10px 24px; position: sticky; top: 0; z-index: 10;
      display: flex; gap: 24px; overflow-x: auto; }
nav a { color: #adb5bd; text-decoration: none; font-size: .85rem; white-space: nowrap; }
nav a:hover { color: #fff; }
section { margin-top: 40px; }
h2 { font-size: 1.4rem; color: #1a1a2e; border-bottom: 2px solid #dee2e6;
     padding-bottom: 8px; margin-bottom: 20px; }
h2 .num { background: #4C72B0; color: #fff; border-radius: 50%;
          width: 28px; height: 28px; display: inline-flex;
          align-items: center; justify-content: center;
          font-size: .85rem; margin-right: 10px; }
h3 { font-size: 1.05rem; color: #343a40; margin: 16px 0 8px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
        gap: 16px; }
.card { background: #fff; border-radius: 10px; padding: 16px;
        box-shadow: 0 1px 4px rgba(0,0,0,.08); }
.card.wide { grid-column: 1 / -1; }
figure { margin: 0; }
figure img { max-width: 100%; border-radius: 6px; }
.caption { font-size: .78rem; color: #6c757d; margin-top: 4px; text-align: center; }
.missing { color: #dc3545; font-size: .85rem; padding: 8px;
           background: #fff3cd; border-radius: 4px; }
table { border-collapse: collapse; width: 100%; font-size: .85rem; margin-top: 12px; }
th { background: #343a40; color: #fff; padding: 7px 10px; text-align: left; }
td { padding: 5px 10px; border-bottom: 1px solid #dee2e6; }
tr:last-child td { border-bottom: none; }
tr:nth-child(even) { background: #f8f9fa; }
footer { margin-top: 60px; text-align: center; color: #adb5bd; font-size: .82rem;
         padding-bottom: 40px; }
"""

NAV_LINKS = [
    ("#rfm", "RFM Segments"), ("#clv", "CLV"), ("#clustering", "Clustering"),
    ("#cohort", "Cohort Retention"), ("#churn", "Churn Model"),
    ("#survival", "Survival"), ("#recs", "Recommendations"),
]


def generate(
    figures_dir: str,
    out_path: str,
    rfm=None,
    retention_summary=None,
) -> None:
    f = figures_dir

    # RFM table
    rfm_table = ""
    if rfm is not None and "Segment" in rfm.columns:
        seg = (rfm.groupby("Segment")
               .agg(Customers=("CustomerID", "count"),
                    AvgRecency=("Recency", "mean"),
                    AvgFrequency=("Frequency", "mean"),
                    AvgMonetary=("Monetary", "mean"))
               .round(1)
               .reset_index()
               .sort_values("Customers", ascending=False))
        rfm_table = f"<h3>Segment Summary</h3>{_table(seg)}"

    # Retention table
    ret_table = ""
    if retention_summary is not None and not retention_summary.empty:
        ret_table = f"<h3>Retention by Cohort (first 12)</h3>{_table(retention_summary.head(12).reset_index())}"

    nav = "".join(f'<a href="{href}">{label}</a>' for href, label in NAV_LINKS)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Analytics Report</title>
<style>{CSS}</style>
</head>
<body>
<header>
  <div class="container">
    <h1>Customer Segmentation &amp; Retention Analysis</h1>
    <p>Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} &mdash; UCI Online Retail Dataset</p>
  </div>
</header>
<nav>{nav}</nav>
<div class="container">

{_section("RFM Segmentation", "1",
    f'<div id="rfm"></div>',
    rfm_table,
    _grid(
        _img(f"{f}/rfm_distributions.png", "Recency / Frequency / Monetary distributions"),
        _img(f"{f}/rfm_heatmap.png", "Avg revenue by R×F score"),
    ),
    _wide(_img(f"{f}/rfm_segments.png", "Customer count and revenue per segment")),
)}

{_section("Customer Lifetime Value", "2",
    f'<div id="clv"></div>',
    _wide(_img(f"{f}/clv_analysis.png", "BG/NBD + Gamma-Gamma 12-month CLV")),
)}

{_section("K-Means / GMM Clustering", "3",
    f'<div id="clustering"></div>',
    _grid(
        _img(f"{f}/cluster_elbow_silhouette.png", "Elbow + silhouette for k selection"),
        _img(f"{f}/cluster_pca.png", "Clusters projected onto PC1/PC2"),
        _img(f"{f}/cluster_radar.png", "Normalised RFM+CLV profile per cluster"),
        _img(f"{f}/cluster_silhouette.png", "Silhouette plot"),
    ),
    _wide(_img(f"{f}/cluster_boxplots.png", "RFM distribution by cluster")),
)}

{_section("Cohort Retention Analysis", "4",
    f'<div id="cohort"></div>',
    ret_table,
    _wide(_img(f"{f}/cohort_retention_heatmap.png", "Customer retention heatmap")),
    _wide(_img(f"{f}/cohort_retention_heatmap_revenue.png", "Revenue retention heatmap")),
    _grid(
        _img(f"{f}/cohort_retention_curves.png", "Retention curves — first 12 cohorts"),
        _img(f"{f}/cohort_avg_retention.png", "Average retention ± 1 std"),
    ),
    _grid(
        _img(f"{f}/cohort_cust_vs_rev_retention.png", "Customer vs revenue retention"),
        _img(f"{f}/cohort_winback.png", "Win-back gap distribution"),
    ),
)}

{_section("Churn Prediction — Ensemble Model", "5",
    f'<div id="churn"></div>',
    _wide(_img(f"{f}/churn_evaluation.png", "ROC, PR, calibration, confusion matrix, Youden's J")),
    _wide(_img(f"{f}/churn_feature_importance.png", "XGBoost / LightGBM feature importance")),
    _wide(_img(f"{f}/churn_risk_tiers.png", "Risk tier distribution + revenue at stake")),
)}

{_section("Survival Analysis", "6",
    f'<div id="survival"></div>',
    _grid(
        _img(f"{f}/survival_km.png", "Kaplan-Meier survival curves by RFM segment"),
        _img(f"{f}/survival_cox.png", "Cox PH hazard ratios (95% CI)"),
    ),
)}

{_section("Actionable Recommendations", "7",
    f'<div id="recs"></div>',
    _wide(_img(f"{f}/recommendations_summary.png", "Customers and revenue at stake by action priority")),
)}

</div>
<footer>Customer Segmentation &amp; Retention Analysis &mdash; UCI Online Retail</footer>
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    log.info("HTML report saved → %s", out_path)
