import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import os

# Create directory for plots
plot_dir = "plots"
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)

# 1. Load Dataset (Titanic)
print("Loading Titanic dataset...")
df = sns.load_dataset('titanic')
df = df.drop(['alive', 'who', 'adult_male', 'deck', 'embark_town'], axis=1)

# 2. Creating training and test sets
X = df.drop('survived', axis=1)
y = df['survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Visualization of Train/Test Split (Conceptual)
plt.figure(figsize=(10, 2))
plt.barh(['Dataset'], [len(df)], color='lightgrey', label='Full Data')
plt.barh(['Dataset'], [len(X_train)], color='skyblue', label='Train (80%)')
plt.barh(['Dataset'], [len(X_test)], left=[len(X_train)], color='salmon', label='Test (20%)')
plt.legend(loc='upper right')
plt.title("Train/Test Split Visualization")
plt.savefig(os.path.join(plot_dir, "train_test_split.png"))
plt.close()

# 3. Missing features
num_imputer = SimpleImputer(strategy='mean')
X_train.loc[:, 'age'] = num_imputer.fit_transform(X_train[['age']]).ravel()
X_test.loc[:, 'age'] = num_imputer.transform(X_test[['age']]).ravel()

cat_imputer = SimpleImputer(strategy='most_frequent')
X_train.loc[:, 'embarked'] = cat_imputer.fit_transform(X_train[['embarked']]).ravel()
X_test.loc[:, 'embarked'] = cat_imputer.transform(X_test[['embarked']]).ravel()

# 4. Managing categorical data (One-Hot Encoding)
cat_cols = ['sex', 'embarked', 'class']
num_cols = ['pclass', 'age', 'sibsp', 'parch', 'fare', 'alone']
encoder = OneHotEncoder(sparse_output=False, drop='first')
X_train_cat = encoder.fit_transform(X_train[cat_cols])
X_test_cat = encoder.transform(X_test[cat_cols])
cat_feature_names = encoder.get_feature_names_out(cat_cols)
X_train_cat_df = pd.DataFrame(X_train_cat, columns=cat_feature_names, index=X_train.index)
X_train_final = pd.concat([X_train[num_cols], X_train_cat_df], axis=1).astype(float)

# 5. Data scaling and normalization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_final)
fare_idx = list(X_train_final.columns).index('fare')

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(X_train_final['fare'], kde=True, color='blue')
plt.title("Before Scaling (Fare)")
plt.subplot(1, 2, 2)
sns.histplot(X_train_scaled[:, fare_idx], kde=True, color='green')
plt.title("After Standard Scaling (Fare)")
plt.savefig(os.path.join(plot_dir, "scaling_effect.png"))
plt.close()

# 6. Whitening
pca_white = PCA(whiten=True)
X_whitened = pca_white.fit_transform(X_train_scaled)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(X_train_scaled[:, 0], X_train_scaled[:, 1], alpha=0.5)
plt.title("Scaled Data (PC1 vs PC2 raw)")
plt.subplot(1, 2, 2)
plt.scatter(X_whitened[:, 0], X_whitened[:, 1], alpha=0.5, color='purple')
plt.title("Whitened Data (Identity Covariance)")
plt.savefig(os.path.join(plot_dir, "whitening_effect.png"))
plt.close()

# 7. Feature selection
selector = SelectKBest(score_func=f_classif, k=5)
X_selected = selector.fit_transform(X_train_scaled, y_train)

# 8. PCA Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train_scaled)
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_train, cmap='viridis', alpha=0.6)
plt.title("PCA visualization of Titanic Clusters")
plt.savefig(os.path.join(plot_dir, "pca_visualization.png"))
plt.close()

# 9. Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(X_train_final.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Feature Correlation Heatmap")
plt.savefig(os.path.join(plot_dir, "correlation_heatmap.png"))
plt.close()

print(f"All 5 detailed plots saved to '{plot_dir}/'")
