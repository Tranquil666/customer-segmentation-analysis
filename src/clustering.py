"""
Customer clustering: K-Means or Gaussian Mixture Model on log-transformed RFM + CLV.

K-Means → hard, spherical clusters (fast, interpretable)
GMM     → soft probabilistic membership (handles elliptical shapes)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples

from src.logger import get_logger

log = get_logger(__name__)


def fit_clusters(
    rfm: pd.DataFrame,
    clv_summary: pd.DataFrame = None,
    method: str = "kmeans",
    k: int = None,
    max_k: int = 8,
    out_dir: str = ".",
) -> tuple[pd.DataFrame, object, StandardScaler]:
    """Fit K-Means or GMM; optionally join CLV features before clustering."""
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()

    if clv_summary is not None:
        clv_cols = clv_summary[["CustomerID", "CLV", "PAlive"]].set_index("CustomerID")
        features = features.join(clv_cols, on=rfm["CustomerID"] if "CustomerID" not in features.columns else "CustomerID")
        features["CLV"] = features["CLV"].fillna(features["CLV"].median())
        features["PAlive"] = features["PAlive"].fillna(0.5)

    # log-compress skewed distributions
    features["Frequency"] = np.log1p(features["Frequency"])
    features["Monetary"] = np.log1p(features["Monetary"])
    if "CLV" in features.columns:
        features["CLV"] = np.log1p(features["CLV"].clip(lower=0))

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    if k is None:
        k = _choose_k(X, method=method, max_k=max_k, out_dir=out_dir)

    log.info("Fitting %s with k=%d…", method.upper(), k)

    if method == "gmm":
        model = GaussianMixture(n_components=k, covariance_type="full",
                                random_state=42, n_init=5)
        labels = model.fit_predict(X)
    else:
        model = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=500)
        labels = model.fit_predict(X)

    sil = silhouette_score(X, labels)
    log.info("Silhouette score: %.4f", sil)

    rfm = rfm.copy()
    rfm["Cluster"] = labels

    if method == "gmm":
        probs = model.predict_proba(X)
        rfm["ClusterConfidence"] = probs.max(axis=1)

    models_dir = os.path.join(out_dir, "..", "models")
    joblib.dump({"model": model, "scaler": scaler, "method": method},
                os.path.join(models_dir, "cluster_model.pkl"))
    log.info("Saved cluster_model.pkl")

    _plot_silhouette(X, labels, k, sil, out_dir)
    _plot_pca(X, labels, k, method, out_dir)
    _plot_cluster_profiles(rfm, out_dir)

    return rfm, model, scaler


def _choose_k(X: np.ndarray, method: str, max_k: int, out_dir: str) -> int:
    ks = range(2, max_k + 1)
    inertias, silhouettes, bics = [], [], []

    for k in ks:
        if method == "gmm":
            m = GaussianMixture(n_components=k, covariance_type="full",
                                random_state=42, n_init=3)
            labels = m.fit_predict(X)
            bics.append(m.bic(X))
        else:
            m = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = m.fit_predict(X)
            inertias.append(m.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    metric_vals = bics if method == "gmm" else inertias
    metric_label = "BIC" if method == "gmm" else "Inertia"

    axes[0].plot(list(ks), metric_vals, "o-", color="#4C72B0", lw=2)
    axes[0].set_xlabel("k"); axes[0].set_ylabel(metric_label)
    axes[0].set_title(f"{'BIC' if method == 'gmm' else 'Elbow'} Method", fontweight="bold")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(list(ks), silhouettes, "o-", color="#C44E52", lw=2)
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Analysis", fontweight="bold")
    axes[1].spines[["top", "right"]].set_visible(False)

    best_k = list(ks)[int(np.argmax(silhouettes))]
    axes[1].axvline(best_k, color="gray", ls="--", alpha=0.7, label=f"Best k={best_k}")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cluster_elbow_silhouette.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    log.info("Optimal k=%d (silhouette=%.4f)", best_k, max(silhouettes))
    return best_k


def _plot_silhouette(X, labels, k, avg_score, out_dir) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    y_lower = 10
    colors = cm.nipy_spectral(np.linspace(0, 1, k))

    for i in range(k):
        vals = np.sort(silhouette_samples(X, labels)[labels == i])
        size = vals.shape[0]
        ax.fill_betweenx(np.arange(y_lower, y_lower + size), 0, vals,
                         color=colors[i], alpha=0.7)
        ax.text(-0.05, y_lower + size / 2, str(i), fontsize=9)
        y_lower += size + 10

    ax.axvline(avg_score, color="red", ls="--", label=f"Avg={avg_score:.3f}")
    ax.set_xlabel("Silhouette Coefficient"); ax.set_ylabel("Cluster")
    ax.set_title(f"Silhouette Plot (k={k})", fontweight="bold"); ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cluster_silhouette.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cluster_silhouette.png")


def _plot_pca(X, labels, k, method, out_dir) -> None:
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab10", k)
    for i in range(k):
        mask = labels == i
        ax.scatter(coords[mask, 0], coords[mask, 1], s=15, alpha=0.5,
                   color=palette[i], label=f"Cluster {i}")
    ax.set_xlabel(f"PC1 ({var[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({var[1]:.1%} var)")
    ax.set_title(f"{method.upper()} Clusters — PCA Projection", fontweight="bold")
    ax.legend(markerscale=2, framealpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cluster_pca.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cluster_pca.png")


def _plot_cluster_profiles(rfm: pd.DataFrame, out_dir: str) -> None:
    base_cols = ["Recency", "Frequency", "Monetary"]
    extra_cols = [c for c in ["CLV", "PAlive"] if c in rfm.columns]
    all_cols = base_cols + extra_cols

    profile = rfm.groupby("Cluster")[all_cols].mean().round(2)
    profile["Count"] = rfm.groupby("Cluster").size()
    log.info("Cluster profiles:\n%s", profile.to_string())

    k = len(profile)
    palette = sns.color_palette("tab10", k)

    # box plots for RFM
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col, color in zip(axes, base_cols, ["#4C72B0", "#55A868", "#C44E52"]):
        data = [rfm[rfm["Cluster"] == i][col].clip(upper=rfm[col].quantile(0.99)).values
                for i in sorted(rfm["Cluster"].unique())]
        bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="black", lw=2))
        for patch, c in zip(bp["boxes"], palette):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_xticklabels([f"C{i}" for i in sorted(rfm["Cluster"].unique())])
        ax.set_title(col, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    plt.suptitle("RFM Distribution by Cluster", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cluster_boxplots.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cluster_boxplots.png")

    # radar chart
    radar_cols = ["Recency", "Frequency", "Monetary"] + extra_cols
    angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles += angles[:1]

    normed = profile[radar_cols].copy()
    normed["Recency"] = 1 - (normed["Recency"] - normed["Recency"].min()) / \
                        (normed["Recency"].max() - normed["Recency"].min() + 1e-9)
    for col in [c for c in radar_cols if c != "Recency"]:
        normed[col] = (normed[col] - normed[col].min()) / \
                      (normed[col].max() - normed[col].min() + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for i, (idx, row) in enumerate(normed.iterrows()):
        vals = row.tolist() + row.tolist()[:1]
        ax.plot(angles, vals, "o-", lw=2, color=palette[i], label=f"Cluster {idx}")
        ax.fill(angles, vals, alpha=0.1, color=palette[i])
    ax.set_thetagrids(np.degrees(angles[:-1]), radar_cols, fontsize=11)
    ax.set_title("Cluster Profiles (normalised)", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "cluster_radar.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved cluster_radar.png")
