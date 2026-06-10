import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# Title and Intro
nb['cells'].append(nbf.v4.new_markdown_cell("# 🎯 AIML Internal-2 Exam Prep: Feature Engineering & Selection\n"
                                          "Based on: **Giuseppe Bonaccorso, 'Machine Learning Algorithms' (2nd Ed)**\n\n"
                                          "This notebook contains:\n"
                                          "1. **Topic-wise code** using textbook datasets.\n"
                                          "2. **Manual Calculation Guides** for exam problems.\n"
                                          "3. **Visualizations** you can replicate in drawings."))

# 1. Data Sets
nb['cells'].append(nbf.v4.new_markdown_cell("## 1. Data Sets\n"
                                          "The textbook uses `load_digits` (classification) and `load_boston` (regression)."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.datasets import load_digits, load_iris\n"
                                       "import pandas as pd\n\n"
                                       "# Load Iris Dataset\n"
                                       "iris = load_iris()\n"
                                       "df = pd.DataFrame(iris.data, columns=iris.feature_names)\n"
                                       "print(f'Features: {iris.feature_names}')\n"
                                       "df.head()"))

# 2. Creating Training and Test Sets
nb['cells'].append(nbf.v4.new_markdown_cell("## 2. Creating Training and Test Sets\n"
                                          "**Rule:** Shuffle before split. Use a `random_state` for reproducibility.\n"
                                          "**Drawing tip:** Show a box divided 75%/25%."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.model_selection import train_test_split\n"
                                       "import matplotlib.pyplot as plt\n\n"
                                       "X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.25, random_state=1000)\n\n"
                                       "plt.figure(figsize=(6,2))\n"
                                       "plt.barh(['Data'], [len(iris.data)], color='lightgrey', label='Full')\n"
                                       "plt.barh(['Data'], [len(X_train)], color='skyblue', label='Train (75%)')\n"
                                       "plt.barh(['Data'], [len(X_test)], left=[len(X_train)], color='salmon', label='Test (25%)')\n"
                                       "plt.title('Train/Test Split')\n"
                                       "plt.legend()\n"
                                       "plt.show()"))

# 3. Categorical Data
nb['cells'].append(nbf.v4.new_markdown_cell("## 3. Managing Categorical Data\n"
                                          "**Label Encoding:** Map words to numbers (0, 1, 2).\n"
                                          "**One-Hot Encoding:** Map words to binary vectors (001, 010, 100)."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.preprocessing import LabelEncoder, OneHotEncoder\n"
                                       "import numpy as np\n\n"
                                       "data = np.array(['Male', 'Female', 'Male', 'Female'])\n\n"
                                       "# 1. Label Encoder\n"
                                       "le = LabelEncoder()\n"
                                       "print(f'Label Encoded: {le.fit_transform(data)}')\n\n"
                                       "# 2. One-Hot Encoder\n"
                                       "oh = OneHotEncoder(sparse_output=False)\n"
                                       "print(f'One-Hot Encoded:\\n{oh.fit_transform(data.reshape(-1,1))}')"))

# 4. Missing Features + Manual Calc
nb['cells'].append(nbf.v4.new_markdown_cell("## 4. Managing Missing Features\n"
                                          "### 📝 Manual Calculation Example\n"
                                          "**Problem:** Feature X has values `[10, NaN, 20, 30]`. Find the value if we use 'Mean' strategy.\n"
                                          "**Step 1:** Sum known values: $10 + 20 + 30 = 60$\n"
                                          "**Step 2:** Count known values: $3$\n"
                                          "**Step 3:** Divide: $60 / 3 = 20.0$\n"
                                          "**Result:** Replace NaN with **20.0**."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.impute import SimpleImputer\n"
                                       "data = [[10], [np.nan], [20], [30]]\n"
                                       "imp = SimpleImputer(strategy='mean')\n"
                                       "print(f'Imputed data:\\n{imp.fit_transform(data)}')"))

# 5. Data Scaling + Manual Calc
nb['cells'].append(nbf.v4.new_markdown_cell("## 5. Data Scaling and Normalization\n"
                                          "### 📝 Manual Calculation: Standardization (Z-score)\n"
                                          "**Formula:** $z = (x - mean) / std$\n\n"
                                          "**Problem:** Scaled the value $x=15$ where $mean=10$ and $std=2$.\n"
                                          "**Step 1:** Calculate difference: $15 - 10 = 5$\n"
                                          "**Step 2:** Divide by std: $5 / 2 = 2.5$\n"
                                          "**Result:** $z = 2.5$"))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.preprocessing import StandardScaler\n"
                                       "data = [[10], [12], [8], [15], [5]]\n"
                                       "scaler = StandardScaler()\n"
                                       "print(f'Standardized:\\n{scaler.fit_transform(data)}')"))

# 6. Whitening
nb['cells'].append(nbf.v4.new_markdown_cell("## 6. Whitening\n"
                                          "Whitening removes correlation and scales variance to 1.\n"
                                          "The covariance matrix becomes the **Identity Matrix (I)**."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.decomposition import PCA\n"
                                       "pca = PCA(whiten=True)\n"
                                       "X_whitened = pca.fit_transform(iris.data)\n"
                                       "print('Whitening completed using PCA(whiten=True)')"))

# 7. Feature Selection
nb['cells'].append(nbf.v4.new_markdown_cell("## 7. Feature Selection and Filtering\n"
                                          "**Variance Threshold:** Removes features with low variance (almost constant values)."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.feature_selection import VarianceThreshold\n"
                                       "data = [[1, 10, 0.1], [1, 12, 0.2], [1, 11, 0.15]]\n"
                                       "vt = VarianceThreshold(threshold=0.0) # Removes columns with ZERO variance\n"
                                       "print(f'Remaining Features:\\n{vt.fit_transform(data)}') # First column (all 1s) will be removed"))

# 8. PCA - Numerical Problem for Exam
nb['cells'].append(nbf.v4.new_markdown_cell("## 8. Principal Component Analysis (PCA)\n"
                                          "### 📝 Step-by-Step Manual Problem (Highly Likely in Exam)\n"
                                          "**Given Data Points:** $A(2,3)$ and $B(4,5)$\n\n"
                                          "**Step 1: Calculate Mean**\n"
                                          "Mean X = $(2+4)/2 = 3$\n"
                                          "Mean Y = $(3+5)/2 = 4$\n\n"
                                          "**Step 2: Center the Data (Subtract Mean)**\n"
                                          "A' = $(2-3, 3-4) = (-1, -1)$\n"
                                          "B' = $(4-3, 5-4) = (1, 1)$\n\n"
                                          "**Step 3: Compute Covariance Matrix**\n"
                                          "$\Sigma = \\frac{1}{n-1} \\begin{pmatrix} (-1)^2+(1)^2 & (-1)(-1)+(1)(1) \\\\ (-1)(-1)+(1)(1) & (-1)^2+(1)^2 \\end{pmatrix} = \\begin{pmatrix} 2 & 2 \\\\ 2 & 2 \\end{pmatrix}$\n\n"
                                          "**Step 4: Find Eigenvalues ($\lambda$)**\n"
                                          "$det(\Sigma - \lambda I) = 0 \\implies (2-\lambda)^2 - 4 = 0$\n"
                                          "$\lambda_1 = 4, \lambda_2 = 0$\n\n"
                                          "**Step 5: Find Eigenvector for $\lambda=4$**\n"
                                          "$(2-4)x + 2y = 0 \\implies -2x + 2y = 0 \\implies x=y$\n"
                                          "**Principal Component 1:** $[1, 1]$ (or normalized $[0.707, 0.707]$)"))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.decomposition import PCA\n"
                                       "data = [[2,3], [4,5]]\n"
                                       "pca = PCA(n_components=1)\n"
                                       "pca.fit(data)\n"
                                       "print(f'PC1 Vector: {pca.components_}')\n"
                                       "print(f'Explained Variance: {pca.explained_variance_}')"))

# 9. Visualization of High-Dimensional Data
nb['cells'].append(nbf.v4.new_markdown_cell("## 9. Visualization of High-Dimensional Data\n"
                                          "Visualizing digits (64 dimensions) in 2D using PCA."))
nb['cells'].append(nbf.v4.new_code_cell("digits = load_digits()\n"
                                       "pca = PCA(n_components=2)\n"
                                       "X_2d = pca.fit_transform(digits.data)\n\n"
                                       "plt.figure(figsize=(8,6))\n"
                                       "plt.scatter(X_2d[:, 0], X_2d[:, 1], c=digits.target, cmap='tab10', alpha=0.6)\n"
                                       "plt.colorbar()\n"
                                       "plt.title('Digits Dataset in 2D (PCA)')\n"
                                       "plt.show()"))

with open('AIML_Internal2_Exam_Prep.ipynb', 'w') as f:
    nbf.write(nb, f)

print('Notebook AIML_Internal2_Exam_Prep.ipynb created successfully!')
