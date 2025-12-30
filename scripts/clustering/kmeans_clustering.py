# %%
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# %%
# Combine training and test sets (after feature engineering) for clustering
# Without labeling (remove the lmax target variable if present)

X_cluster = pd.concat([X_train, X_test], axis=0)
print("Combined shape:", X_cluster.shape)

# %%
plt.figure(figsize=(3.25, 2.55), dpi=600)
Ks = range(1, 11)
inertias = []

for k in Ks:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_cluster)   
    inertias.append(km.inertia_)

plt.plot(Ks, inertias, marker="o")
plt.xlabel("k")
#WSS = Within-Cluster-Sum of Squares
plt.ylabel("Inertia (WSS)")
plt.title("Elbow method")
plt.savefig("plots_collection/elbow_method.png", dpi=600, bbox_inches='tight')
plt.show()


# %%
#Plot cluster of data points in 2D feature space after PCA reduction
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_cluster)

#K=5 chosen from elbow method
kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(X_2d)
centers_2d = kmeans.cluster_centers_

plt.figure(figsize=(3.25, 2.55), dpi=600)
#Plot data points colored by cluster labels
plt.scatter(
    X_2d[:, 0], X_2d[:, 1],
    c=labels,
    cmap="tab20",
    s=20,
    edgecolors="k",
    linewidth=0.2,
)
#Plot cluster centers
plt.scatter(
    centers_2d[:, 0], centers_2d[:, 1],
    c="red",
    s=80,
    marker="o",
    alpha=0.5,
)

#Highlight the samples aroung BR D85* variants (lmax= 590-622 nm)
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
plt.savefig("plots_collection/kmeansclustering.png", dpi=600, bbox_inches='tight')

plt.tight_layout()
plt.show()



