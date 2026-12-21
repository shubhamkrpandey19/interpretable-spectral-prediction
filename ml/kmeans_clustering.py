#!/usr/bin/env python3
"""K-means clustering of the feature space, visualised with PCA (Fig S2).

Uses the training and test sets from preprocess.py (70 Lasso-selected features), without
the λmax target. Writes an elbow plot for k = 1-10 (panel A) and a 2D PCA plot with the
k = 5 clusters (panel B).

Panel B rings the sequences that share one encoding and therefore sit on a single
coordinate: the most frequent encoding among the test sequences with λmax between 590 and
622 nm, together with the training sequences carrying the same encoding. These receive the
same prediction and form the horizontal trend in the parity plot of Fig 3.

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

# Figure settings used for the paper figures (Helvetica falls back to Arial or DejaVu Sans)
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 10,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "lines.linewidth": 1.0,
    "lines.markersize": 3,
    "figure.figsize": (3.25, 2.44),
    "figure.dpi": 600,
    "axes.grid": False,
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.5,
    "legend.frameon": False,
})

# Number of k-means initialisations. The scikit-learn default of a single start does not
# converge well enough here and leaves a bumpy elbow curve.
N_INIT = 100


def elbow(k_values, inertias):
    """k at the largest distance from the line joining the first and last point."""
    x = (np.array(k_values) - k_values[0]) / (k_values[-1] - k_values[0])
    w = np.array(inertias)
    y = (w - w.min()) / (w.max() - w.min())
    return k_values[int(np.argmax(np.abs(x + y - 1) / np.sqrt(2)))]


def shared_encoding(X_train, X_test, y_test):
    """Row labels of the sequences that share the most frequent encoding of the plateau."""
    key_test = X_test.apply(lambda r: tuple(r.values), axis=1)
    key = key_test[(y_test >= 590) & (y_test <= 622)].value_counts().idxmax()
    key_train = X_train.apply(lambda r: tuple(r.values), axis=1)
    return list(key_train[key_train == key].index) + list(key_test[key_test == key].index)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoded", default=ENCODED)
    parser.add_argument("--outdir", default=ROOT / "work/clustering")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, _, y_test, _, _ = load_and_split(args.encoded)

    # Combine training and test sets (after feature engineering) for clustering,
    # without the λmax target. Rows are indexed by sequence name.
    names = pd.read_csv(args.encoded, usecols=["Name"])["Name"]
    shared_idx = shared_encoding(X_train, X_test, y_test)
    X_cluster = pd.concat([X_train, X_test], axis=0)
    shared = [X_cluster.index.get_loc(i) for i in shared_idx]
    X_cluster.index = names.loc[X_cluster.index].values
    print("Combined shape:", X_cluster.shape)
    print("Sequences sharing one encoding:", len(shared))

    # Panel A: elbow method
    Ks = list(range(1, 11))
    inertias = [KMeans(n_clusters=k, random_state=42, n_init=N_INIT).fit(X_cluster).inertia_
                for k in Ks]
    k_elbow = elbow(Ks, inertias)
    print("Elbow at k =", k_elbow)

    fig, ax = plt.subplots(figsize=(3.25, 2.44), dpi=600, layout="constrained")
    ax.plot(Ks, inertias, marker="o")
    ax.axvline(k_elbow, color="red", lw=0.8, ls="--", alpha=0.8)
    ax.annotate(f"k = {k_elbow}", xy=(k_elbow, max(inertias)),
                xytext=(k_elbow + 0.25, max(inertias) * 0.97),
                color="red", fontsize=7, va="top", ha="left")
    ax.set_xlabel("k")
    # WSS = Within-Cluster-Sum of Squares
    ax.set_ylabel("Inertia (WSS)")
    fig.savefig(outdir / "elbow_method.png", dpi=600)
    plt.close(fig)

    # Panel B: cluster the data points in 2D feature space after PCA reduction
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_cluster)

    # K=5 chosen from elbow method
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=N_INIT)
    labels = kmeans.fit_predict(X_2d)
    centers_2d = kmeans.cluster_centers_

    fig, ax = plt.subplots(figsize=(3.25, 2.44), dpi=600, layout="constrained")
    # Data points coloured by cluster label
    ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab20", s=20,
               edgecolors="k", linewidth=0.2)
    # Cluster centres
    ax.scatter(centers_2d[:, 0], centers_2d[:, 1], c="red", s=80, marker="o", alpha=0.5,
               label="cluster centre")
    # Sequences that share one encoding and overlap in a single point
    ax.scatter(X_2d[shared, 0], X_2d[shared, 1], facecolors="none", edgecolors="magenta",
               s=60, linewidths=1.0, marker="o",
               label=f"identical encoding (n = {len(shared)})")

    variance = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({variance[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.1f}% variance)")
    ax.legend(loc="lower left", fontsize=6, handletextpad=0.3, borderpad=0.1,
              borderaxespad=0.3, labelspacing=0.3)
    fig.savefig(outdir / "kmeansclustering.png", dpi=600)
    plt.close(fig)
    print(f"Wrote plots to {outdir}")


if __name__ == "__main__":
    main()
