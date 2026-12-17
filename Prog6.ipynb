import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA

# Load Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# 1. Normalization (Min-Max Scaling: 0 to 1)
minmax = MinMaxScaler()
X_norm = pd.DataFrame(minmax.fit_transform(X), columns=X.columns)
print("Normalized Data (first 5 rows):\n", X_norm.head())

# 2. Standardization (Z-score scaling: mean=0, std=1)
scaler = StandardScaler()
X_std = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
print("\nStandardized Data (first 5 rows):\n", X_std.head())

# 3. PCA (Reduce 4 features -> 2 principal components)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_std)

print("\nExplained Variance Ratio:", pca.explained_variance_ratio_)
print(f"Total Variance Retained: {sum(pca.explained_variance_ratio_) * 100:.2f}%")

# Visualize PCA result
plt.figure(figsize=(8, 5))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', edgecolor='k', s=60)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA on Iris Dataset (4D -> 2D)')
plt.colorbar(scatter, label='Class')
plt.grid(True)
plt.show()
