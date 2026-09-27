#!/usr/bin/env python3
"""K-means clustering of the feature space, visualised with PCA (Fig S2).

Uses the training and test sets from preprocess.py (70 Lasso-selected features), without
the λmax target. Writes an elbow plot (k = 1-10) and a 2D PCA plot with k = 5 clusters,
highlighting BR D85 variants.

Run from the repository root:
    python ml/kmeans_clustering.py        # -> work/clustering/
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from preprocess import ENCODED, ROOT, load_and_split

# Font used in the paper figures (falls back to Arial or DejaVu Sans if Helvetica is not installed)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoded", default=ENCODED)
    parser.add_argument("--outdir", default=ROOT / "work/clustering")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, _, _, _, _ = load_and_split(args.encoded)

    # Combine training and test sets (after feature engineering) for clustering,
    # without the λmax target. Rows are indexed by sequence name.
    names = pd.read_csv(args.encoded, usecols=["Name"])["Name"]
    X_cluster = pd.concat([X_train, X_test], axis=0)
    X_cluster.index = names.loc[X_cluster.index].values
    print("Combined shape:", X_cluster.shape)

    # Elbow method
    plt.figure(figsize=(3.25, 2.55), dpi=600)
    Ks = range(1, 11)
    inertias = []

    for k in Ks:
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X_cluster)
        inertias.append(km.inertia_)

    plt.plot(Ks, inertias, marker="o")
    plt.xlabel("k")
    # WSS = Within-Cluster-Sum of Squares
    plt.ylabel("Inertia (WSS)")
    plt.title("Elbow method")
    plt.savefig(outdir / "elbow_method.png", dpi=600, bbox_inches='tight')
    plt.close()

    # Plot cluster of data points in 2D feature space after PCA reduction
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_cluster)

    # K=5 chosen from elbow method
    kmeans = KMeans(n_clusters=5, random_state=42)
    labels = kmeans.fit_predict(X_2d)
    centers_2d = kmeans.cluster_centers_

    plt.figure(figsize=(3.25, 2.55), dpi=600)
    # Plot data points colored by cluster labels
    plt.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=labels,
        cmap="tab20",
        s=20,
        edgecolors="k",
        linewidth=0.2,
    )
    # Plot cluster centers
    plt.scatter(
        centers_2d[:, 0], centers_2d[:, 1],
        c="red",
        s=80,
        marker="o",
        alpha=0.5,
    )

    # Highlight the samples around BR D85* variants (lmax = 590-622 nm)
    mask = X_cluster.index.to_series().str.startswith("BR D85")
    idxs = np.where(mask)[0]

    plt.scatter(
        X_2d[idxs, 0], X_2d[idxs, 1],
        facecolors="none",
        edgecolors="magenta",
        s=60,
        linewidths=1.0,
        marker="o",
        label="BR D85 variants",
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("KMeans clusters (PCA 2D)")
    plt.savefig(outdir / "kmeansclustering.png", dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Wrote plots to {outdir}  (BR D85 variants highlighted: {len(idxs)})")


if __name__ == "__main__":
    main()
