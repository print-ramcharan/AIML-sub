import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import os

# Create directory for artifacts if needed
out_dir = "/Users/ram/Desktop/AIML-sub/plots"
os.makedirs(out_dir, exist_ok=True)

# 1. Train/Test Split Visualization
np.random.seed(42)
X = np.linspace(0, 10, 100)
y = 2 * X + 1 + np.random.randn(100) * 2

indices = np.random.permutation(len(X))
train_idx, test_idx = indices[:80], indices[80:]

plt.figure(figsize=(6, 4))
plt.scatter(X[train_idx], y[train_idx], color='blue', label='Training Data', alpha=0.7)
plt.scatter(X[test_idx], y[test_idx], color='red', marker='x', label='Test Data', s=60)
plt.title("Train vs Test Split (80/20)")
plt.xlabel("Feature (X)")
plt.ylabel("Target (Y)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{out_dir}/train_test_split.png")
plt.close()

# 2. Scaling and Normalization Visualization
X_unscaled = np.random.randn(100, 2)
X_unscaled[:, 0] = X_unscaled[:, 0] * 10 + 50 # Feature 1: mean 50, std 10
X_unscaled[:, 1] = X_unscaled[:, 1] * 0.1 + 0.5 # Feature 2: mean 0.5, std 0.1

X_scaled = (X_unscaled - np.mean(X_unscaled, axis=0)) / np.std(X_unscaled, axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.scatter(X_unscaled[:, 0], X_unscaled[:, 1], alpha=0.6)
ax1.set_title("Before Scaling")
ax1.set_xlabel("Feature 1 (Range: ~20 to 80)")
ax1.set_ylabel("Feature 2 (Range: ~0.2 to 0.8)")

ax2.scatter(X_scaled[:, 0], X_scaled[:, 1], color='green', alpha=0.6)
ax2.set_title("After Standardization (Z-score)")
ax2.set_xlabel("Feature 1 (Mean 0, Variance 1)")
ax2.set_ylabel("Feature 2 (Mean 0, Variance 1)")

plt.tight_layout()
plt.savefig(f"{out_dir}/scaling.png")
plt.close()

# 3. PCA Visualization
np.random.seed(42)
# Correlated data
mean = [0, 0]
cov = [[1, 0.8], [0.8, 1]]
X_pca = np.random.multivariate_normal(mean, cov, 200)

pca = PCA(n_components=2)
pca.fit(X_pca)

plt.figure(figsize=(6, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, label='Data')
for length, vector in zip(pca.explained_variance_, pca.components_):
    v = vector * 2 * np.sqrt(length)
    plt.annotate('', pca.mean_ + v, pca.mean_, arrowprops=dict(arrowstyle='->', linewidth=2, color='red'))
plt.title("Principal Component Analysis (PCA)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.axis('equal')
plt.grid(True)
plt.savefig(f"{out_dir}/pca_directions.png")
plt.close()

# 4. Whitening Visualization
# Whitened data has identity covariance matrix
pca_whiten = PCA(whiten=True)
X_whitened = pca_whiten.fit_transform(X_pca)

plt.figure(figsize=(6, 5))
plt.scatter(X_whitened[:, 0], X_whitened[:, 1], alpha=0.5, color='purple')
plt.title("Whitened Data")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.axis('equal')
plt.grid(True)
plt.savefig(f"{out_dir}/whitening.png")
plt.close()

print(f"Plots saved to {out_dir}")
