"""
Customer Segmentation & Retention Analysis Pipeline
====================================================
Run: python main.py [--skip-download] [--k N] [--method kmeans|gmm]
          [--churn-days N] [--churn-threshold auto|0.45]
"""

import os
import sys
import argparse
import yaml
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(ROOT, "outputs", "figures")
MODELS  = os.path.join(ROOT, "outputs", "models")
REPORTS = os.path.join(ROOT, "outputs", "reports")

sys.path.insert(0, ROOT)

from src.logger import get_logger
from src import (
    data_loader, preprocessing,
    rfm_analysis, clustering,
    cohort_analysis, churn_model,
    clv_model, survival_analysis,
    recommendations, report,
)


def load_config() -> dict:
    path = os.path.join(ROOT, "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args(cfg: dict):
    p = argparse.ArgumentParser(description="Customer Segmentation & Retention Pipeline")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--k", type=int, default=cfg["clustering"]["k"])
    p.add_argument("--method", default=cfg["clustering"]["method"],
                   choices=["kmeans", "gmm"])
    p.add_argument("--churn-days", type=int, default=cfg["churn"]["days"])
    p.add_argument("--churn-threshold", default=cfg["churn"]["threshold"])
    return p.parse_args()


def main():
    cfg = load_config()
    args = parse_args(cfg)
    log = get_logger("pipeline",
                     level=cfg["logging"]["level"],
                     log_file=os.path.join(ROOT, cfg["logging"]["file"]))

    churn_model.CHURN_DAYS = args.churn_days
    survival_analysis.CHURN_DAYS = args.churn_days

    log.info("=" * 58)
    log.info("  CUSTOMER SEGMENTATION & RETENTION ANALYSIS PIPELINE")
    log.info("=" * 58)

    # ── 1. Load & clean ──────────────────────────────────────────
    log.info("── Step 1/7 · Load & Clean")
    raw = data_loader.load_raw(force_download=not args.skip_download)
    df  = preprocessing.clean(raw)

    # ── 2. RFM Segmentation ──────────────────────────────────────
    log.info("── Step 2/7 · RFM Segmentation")
    rfm = rfm_analysis.compute_rfm(df)
    rfm_analysis.plot_rfm_distribution(rfm, FIGURES)
    rfm_analysis.plot_segment_treemap(rfm, FIGURES)
    rfm_analysis.plot_rfm_heatmap(rfm, FIGURES)

    # ── 3. CLV Model ─────────────────────────────────────────────
    log.info("── Step 3/7 · Customer Lifetime Value (BG/NBD + Gamma-Gamma)")
    clv_cfg = cfg["clv"]
    clv_summary_raw = clv_model.build_summary(df)
    bgf = clv_model.fit_bgnbd(clv_summary_raw, penalizer=clv_cfg["penalizer_coef"])
    ggf = clv_model.fit_gamma_gamma(clv_summary_raw, penalizer=clv_cfg["penalizer_coef"])
    clv_summary = clv_model.compute_clv(
        clv_summary_raw, bgf, ggf,
        months=clv_cfg["time_horizon_months"],
        margin=clv_cfg["margin"],
    )
    clv_model.plot_clv(clv_summary, FIGURES)
    clv_model.save_models(bgf, ggf, MODELS)
    clv_summary.to_csv(os.path.join(ROOT, "outputs", "clv_summary.csv"), index=False)

    # ── 4. K-Means / GMM Clustering ──────────────────────────────
    log.info("── Step 4/7 · Clustering (%s)", args.method.upper())
    rfm_clustered, cluster_model, scaler = clustering.fit_clusters(
        rfm,
        clv_summary=clv_summary,
        method=args.method,
        k=args.k,
        max_k=cfg["clustering"]["max_k"],
        out_dir=FIGURES,
    )
    rfm = rfm_clustered

    # ── 5. Cohort Retention Analysis ─────────────────────────────
    log.info("── Step 5/7 · Cohort Retention Analysis")
    cohort_matrix, retention = cohort_analysis.build_cohort_matrix(df)
    rev_matrix, rev_retention = cohort_analysis.build_revenue_cohort(df)
    winback = cohort_analysis.winback_analysis(df)

    cohort_analysis.plot_retention_heatmap(retention, FIGURES, label="Customer")
    cohort_analysis.plot_retention_heatmap(rev_retention, FIGURES, label="Revenue")
    cohort_analysis.plot_retention_curves(retention, FIGURES)
    cohort_analysis.plot_average_retention(retention, FIGURES)
    cohort_analysis.plot_customer_vs_revenue_retention(retention, rev_retention, FIGURES)
    cohort_analysis.plot_winback(winback, df, FIGURES)

    ret_summary = cohort_analysis.retention_summary(retention)

    # ── 6. Churn Prediction Model ─────────────────────────────────
    log.info("── Step 6/7 · Churn Prediction (Ensemble)")
    churn_threshold = args.churn_threshold
    if churn_threshold != "auto":
        churn_threshold = float(churn_threshold)

    churn_features = churn_model.build_features(df)
    ensemble = churn_model.train(churn_features, FIGURES, threshold=churn_threshold)
    churn_probs = churn_model.predict_proba(churn_features, ensemble)
    churn_features["ChurnProbability"] = churn_probs
    churn_features.to_csv(os.path.join(ROOT, "outputs", "churn_features.csv"), index=False)

    # ── 6b. Survival Analysis ─────────────────────────────────────
    log.info("── Step 6b/7 · Survival Analysis (Kaplan-Meier + Cox PH)")
    surv_df = survival_analysis.build_survival_df(
        df, min_purchases=cfg["survival"]["min_purchases"]
    )
    survival_analysis.fit_kaplan_meier(surv_df, rfm, FIGURES)
    survival_analysis.fit_cox_ph(surv_df, FIGURES)

    # ── 7. Recommendations ───────────────────────────────────────
    log.info("── Step 7/7 · Recommendations Engine")
    recs = recommendations.build(rfm, churn_features, clv_summary, churn_probs)
    recommendations.plot_recommendations(recs, FIGURES)
    recommendations.save(recs, os.path.join(ROOT, "outputs"))

    # ── Save all CSVs ────────────────────────────────────────────
    rfm.to_csv(os.path.join(ROOT, "outputs", "rfm_segments.csv"), index=False)
    cohort_matrix.to_csv(os.path.join(ROOT, "outputs", "cohort_matrix.csv"))
    retention.to_csv(os.path.join(ROOT, "outputs", "retention_rates.csv"))
    rev_retention.to_csv(os.path.join(ROOT, "outputs", "revenue_retention_rates.csv"))
    winback.to_csv(os.path.join(ROOT, "outputs", "winback.csv"), index=False)
    log.info("Output CSVs saved")

    # ── HTML Report ──────────────────────────────────────────────
    log.info("── Generating HTML Report")
    report_path = os.path.join(REPORTS, "customer_analysis_report.html")
    report.generate(FIGURES, report_path, rfm=rfm, retention_summary=ret_summary)

    n_figs   = len(os.listdir(FIGURES))
    n_models = len(os.listdir(MODELS))
    log.info("=" * 58)
    log.info("  PIPELINE COMPLETE")
    log.info("  Report  : outputs/reports/customer_analysis_report.html")
    log.info("  Dashboard: streamlit run app.py")
    log.info("  Figures : outputs/figures/  (%d files)", n_figs)
    log.info("  Models  : outputs/models/   (%d files)", n_models)
    log.info("=" * 58)


if __name__ == "__main__":
    main()
