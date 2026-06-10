import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# 1. Title and Mind Map
nb['cells'].append(nbf.v4.new_markdown_cell("# 🌟 The Ultimate AIML Internal-2 Exam Bible\n"
                                          "### Topics: Feature Selection & Engineering\n\n"
                                          "![Feature Engineering Mind Map](mindmap.png)\n\n"
                                          "---"))

# 2. Cheat Sheet Table
nb['cells'].append(nbf.v4.new_markdown_cell("## 📝 Formula Cheat Sheet (Memorize These!)\n\n"
                                          "| Technique | Formula | Key Insight |\n"
                                          "| :--- | :--- | :--- |\n"
                                          "| **Min-Max Scaling** | $X_{norm} = \\frac{X - X_{min}}{X_{max} - X_{min}}$ | Squashes data into range $[0, 1]$ |\n"
                                          "| **Standardization** | $z = \\frac{X - \\mu}{\\sigma}$ | Centers at 0, Variance = 1 |\n"
                                          "| **Covariance Matrix** | $\\Sigma = \\frac{1}{n-1} X^T X$ | Captures relations between features |\n"
                                          "| **PCA Projection** | $X' = X \\cdot V_k$ | Projects data onto $k$ eigenvectors |\n"
                                          "| **Variance Ratio** | $\\frac{\\lambda_i}{\\sum \\lambda_j}$ | Percentage of info in $i$-th component |"))

# 3. Topic 1: Missing Values (Theory + Calculation)
nb['cells'].append(nbf.v4.new_markdown_cell("## 1. Managing Missing Features\n"
                                          "**Scenario:** You have a dataset where some values are missing (NaN).\n\n"
                                          "### 📝 Manual Calculation Problem:\n"
                                          "**Question:** Given column $A = [2, NaN, 4, 8, 10, NaN]$, calculate the missing values using **Mean Imputation**.\n\n"
                                          "**Step 1:** Sum the known values: $2 + 4 + 8 + 10 = 24$\n"
                                          "**Step 2:** Count the known entries: $4$\n"
                                          "**Step 3:** Calculate Mean: $24 / 4 = 6$\n"
                                          "**Final Column:** $[2, 6, 4, 8, 10, 6]$"))
nb['cells'].append(nbf.v4.new_code_cell("import numpy as np\n"
                                       "from sklearn.impute import SimpleImputer\n"
                                       "A = np.array([[2], [np.nan], [4], [8], [10], [np.nan]])\n"
                                       "imp = SimpleImputer(strategy='mean')\n"
                                       "print(f'Original:\\n{A.flatten()}')\n"
                                       "print(f'Imputed:\\n{imp.fit_transform(A).flatten()}')"))

# 4. Topic 2: Normalization (Manual steps)
nb['cells'].append(nbf.v4.new_markdown_cell("## 2. Scaling & Normalization\n"
                                          "### 📝 Manual Calculation: Min-Max Scaling\n"
                                          "**Question:** Scale the value $x=15$ in a list $[5, 10, 15, 20, 25]$ to range $[0, 1]$.\n\n"
                                          "**Step 1:** Find $X_{min} = 5$ and $X_{max} = 25$\n"
                                          "**Step 2:** Apply Formula: $X_{norm} = \\frac{15 - 5}{25 - 5}$\n"
                                          "**Step 3:** Calculate: $10 / 20 = 0.5$\n"
                                          "**Result:** $x_{norm} = 0.5$"))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.preprocessing import MinMaxScaler\n"
                                       "data = [[5], [10], [15], [20], [25]]\n"
                                       "scaler = MinMaxScaler()\n"
                                       "print(f'Scaled values:\\n{scaler.fit_transform(data).flatten()}')"))

# 5. Topic 3: Discretization & Binning (Russell & Norvig Special)
nb['cells'].append(nbf.v4.new_markdown_cell("## 3. Discretization (Binning)\n"
                                          "**Concept:** Turning continuous numbers into categories (e.g., Age 0-18 -> 'Child', 18-60 -> 'Adult').\n\n"
                                          "**Two Types:**\n"
                                          "1. **Equal Width:** Divide the range $[min, max]$ into $N$ equal intervals.\n"
                                          "2. **Equal Frequency:** Each bin has the same number of data points."))
nb['cells'].append(nbf.v4.new_code_cell("import pandas as pd\n"
                                       "ages = [5, 12, 18, 24, 30, 45, 60, 75]\n"
                                       "# Equal width binning into 3 categories\n"
                                       "bins = pd.cut(ages, bins=3, labels=['Young', 'Middle', 'Senior'])\n"
                                       "print(pd.DataFrame({'Age': ages, 'Category': bins}))"))

# 6. Topic 4: PCA - The Numerical Calculation Masterclass
nb['cells'].append(nbf.v4.new_markdown_cell("## 4. PCA: Step-by-Step Numerical Solving\n"
                                          "**Problem:** Find the first Principal Component for data points: $P_1(1,1)$ and $P_2(3,3)$.\n\n"
                                          "**Step 1: Mean Centering**\n"
                                          "- Mean X = $(1+3)/2 = 2$\n"
                                          "- Mean Y = $(1+3)/2 = 2$\n"
                                          "- Centered Data: $A(1-2, 1-2) = (-1, -1)$ and $B(3-2, 3-2) = (1, 1)$\n\n"
                                          "**Step 2: Covariance Matrix ($\Sigma$)**\n"
                                          "$\\Sigma = \\frac{1}{2-1} \\begin{pmatrix} (-1)^2+1^2 & (-1)(-1)+1*1 \\\\ (-1)(-1)+1*1 & (-1)^2+1^2 \\end{pmatrix} = \\begin{pmatrix} 2 & 2 \\\\ 2 & 2 \\end{pmatrix}$\n\n"
                                          "**Step 3: Characteristic Equation**\n"
                                          "$|\\Sigma - \\lambda I| = 0 \\implies (2-\\lambda)(2-\\lambda) - (2)(2) = 0$\n"
                                          "$\\lambda^2 - 4\\lambda = 0 \\implies \\lambda(\\lambda-4) = 0$\n"
                                          "**Eigenvalues:** $\\lambda_1 = 4, \\lambda_2 = 0$\n\n"
                                          "**Step 4: Eigenvector for $\\lambda_1=4$**\n"
                                          "$\\begin{pmatrix} 2-4 & 2 \\\\ 2 & 2-4 \\end{pmatrix} \\begin{pmatrix} x \\\\ y \\end{pmatrix} = 0 \\implies -2x + 2y = 0 \\implies x=y$\n"
                                          "**Normalized Eigenvector:** $\\begin{pmatrix} \\frac{1}{\\sqrt{2}} \\\\ \\frac{1}{\\sqrt{2}} \\end{pmatrix} \\approx \\begin{pmatrix} 0.707 \\\\ 0.707 \\end{pmatrix}$"))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.decomposition import PCA\n"
                                       "data = [[1,1], [3,3]]\n"
                                       "pca = PCA(n_components=1)\n"
                                       "pca.fit(data)\n"
                                       "print(f'Eigenvector (PC1): {pca.components_.flatten()}')\n"
                                       "print(f'Eigenvalue (Variance): {pca.explained_variance_}')"))

# 7. Visualization of High-Dim (Seaborn Enhanced)
nb['cells'].append(nbf.v4.new_markdown_cell("## 5. Visualizing High-D Clusters\n"
                                          "Using the **Breast Cancer** dataset (30 features) reduced to 2D."))
nb['cells'].append(nbf.v4.new_code_cell("from sklearn.datasets import load_breast_cancer\n"
                                       "import seaborn as sns\n"
                                       "cancer = load_breast_cancer()\n"
                                       "X_pca = PCA(n_components=2).fit_transform(cancer.data)\n\n"
                                       "plt.figure(figsize=(10,7))\n"
                                       "sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cancer.target, palette='viridis', alpha=0.7)\n"
                                       "plt.title('Breast Cancer Dataset PCA (30D -> 2D)')\n"
                                       "plt.xlabel('PC1')\n"
                                       "plt.ylabel('PC2')\n"
                                       "plt.legend(['Malignant', 'Benign'])\n"
                                       "plt.show()"))

# 8. Mock Exam Section
nb['cells'].append(nbf.v4.new_markdown_cell("## 📝 Mock Exam Practice (Self-Test)\n\n"
                                          "1. **Theory:** What is the main difference between Filter and Wrapper feature selection methods?\n"
                                          "   - *Answer:* Filter uses statistical measures independent of the model; Wrapper uses a specific model's performance as a metric.\n\n"
                                          "2. **Numerical:** If a dataset has variance $\\Sigma = [10, 20, 30, 40]$, which feature would `VarianceThreshold(threshold=25)` remove?\n"
                                          "   - *Answer:* It removes features 1 and 2 (variances 10 and 20).\n\n"
                                          "3. **Theory:** Why do we normalize data before PCA?\n"
                                          "   - *Answer:* PCA is variance-maximization. Features with large scales will dominate the components even if they aren't informative."))

with open('AIML_Internal2_Ultimate_Guide.ipynb', 'w') as f:
    nbf.write(nb, f)

print('Ultimate Guide Created Successfully!')
