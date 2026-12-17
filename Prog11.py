import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Generate sample data
X, _ = make_blobs(n_samples=60, centers=3, cluster_std=0.9, random_state=42)

# 1. Build and plot Dendrogram
linked = linkage(X, method='ward')

plt.figure(figsize=(10, 5))
dendrogram(linked, truncate_mode='lastp', p=20, leaf_rotation=45, leaf_font_size=10)
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)')
plt.xlabel('Cluster Index / Sample Size')
plt.ylabel('Euclidean Distance')
plt.show()

# 2. Apply Agglomerative Clustering (n_clusters=3)
agg = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = agg.fit_predict(X)

plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='plasma', s=50, edgecolor='k')
plt.title('Agglomerative Clustering Results (3 Clusters)')
plt.grid(True)
plt.show()
