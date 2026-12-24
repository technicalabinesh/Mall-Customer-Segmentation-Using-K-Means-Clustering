# Mall Customer Segmentation Using K-Means Clustering

An end-to-end unsupervised machine learning project that groups mall customers into distinct behavioral segments using **K-Means Clustering**. By analyzing attributes such as **Annual Income** and **Spending Score**, this project transforms raw customer records into actionable personas that retail teams can use for targeted marketing, loyalty programs, and revenue optimization.

---

## Table of Contents

1. [Problem Statement & Business Objective](#problem-statement--business-objective)
2. [Dataset Overview](#dataset-overview)
3. [Repository Structure](#repository-structure)
4. [Detailed Workflow & Methodology](#detailed-workflow--methodology)
   - [Step 1: Exploratory Data Analysis (EDA)](#step-1-exploratory-data-analysis-eda)
   - [Step 2: Feature Selection & Scaling](#step-2-feature-selection--scaling)
   - [Step 3: How K-Means Clustering Works](#step-3-how-k-means-clustering-works)
   - [Step 4: Finding the Optimal Number of Clusters (k)](#step-4-finding-the-optimal-number-of-clusters-k)
   - [Step 5: Model Training & Cluster Assignment](#step-5-model-training--cluster-assignment)
   - [Step 6: Visualization & Cluster Profiling](#step-6-visualization--cluster-profiling)
5. [Business Insights & Marketing Strategy](#business-insights--marketing-strategy)
6. [Tech Stack](#tech-stack)
7. [Getting Started](#getting-started)
8. [Future Improvements](#future-improvements)
9. [License](#license)

---

## Problem Statement & Business Objective

Retail businesses often treat all shoppers the same—sending identical discounts, emails, and promotions to everyone. This lowers campaign ROI and misses opportunities to retain high-value customers or activate under-spending segments.

**Goal:** Use unsupervised learning (**K-Means Clustering**) to discover natural groupings within mall customer data so marketing teams can design data-driven, segment-specific campaigns.

---

## Dataset Overview

The dataset (`Mall_Customers.csv`) contains demographic and purchasing behavior details for mall customers.

| Feature | Description | Type | Role in Clustering |
| :--- | :--- | :--- | :--- |
| `CustomerID` | Unique identifier assigned to each customer | Integer | Excluded (identifier only) |
| `Gender` | Gender of the customer (Male / Female) | Categorical | Used for EDA & profiling |
| `Age` | Age of the customer (in years) | Numerical | Used for EDA & profiling |
| `Annual Income (k$)` | Annual income of the customer in thousands of USD | Numerical | Primary clustering feature |
| `Spending Score (1-100)` | Score assigned by the mall based on customer behavior and spending nature | Numerical | Primary clustering feature |

---

## Repository Structure

```text
Mall-Customer-Segmentation-Using-K-Means-Clustering/
├── LICENSE                                # Project license
├── Mall_Customer_Clustering_KMeans.ipynb  # Full EDA, modeling, evaluation & plots
├── Mall_Customers.csv                     # Raw customer dataset
└── README.md                              # Project documentation
```

---

## Detailed Workflow & Methodology

### Step 1: Exploratory Data Analysis (EDA)
Before modeling, the notebook thoroughly explores the dataset to understand its shape, quality, and patterns:
- **Data Inspection:** Check dimensions, column data types, and summary statistics (mean, median, standard deviation, min/max).
- **Data Quality Checks:** Verify whether there are any missing values or duplicate records.
- **Univariate & Bivariate Distributions:** Visualize the distributions of `Age`, `Annual Income (k$)`, `Spending Score (1-100)`, and `Gender` using histograms, boxplots, and scatter plots to spot outliers and natural groupings.

### Step 2: Feature Selection & Scaling
- **Feature Selection:** `Annual Income (k$)` and `Spending Score (1-100)` are selected as the primary input features because they directly represent purchasing power and spending behavior. Non-predictive identifiers like `CustomerID` are dropped.
- **Feature Scaling (`StandardScaler`):** K-Means relies on **Euclidean distance** to measure similarity between data points. If one feature has a much larger numeric range than another, it dominates the distance calculation. Standardization rescales features to have a mean of `0` and a standard deviation of `1`:

  $$z = \frac{x - \mu}{\sigma}$$

  where $x$ is the original value, $\mu$ is the feature mean, and $\sigma$ is the feature standard deviation.

### Step 3: How K-Means Clustering Works
K-Means partitions $n$ customers into $k$ non-overlapping clusters by repeating two steps until convergence:
1. **Initialization:** Place $k$ initial cluster centroids in the feature space (using `k-means++` for smarter, faster convergence).
2. **Assignment Step:** Assign each customer to the nearest centroid based on Euclidean distance.
3. **Update Step:** Recalculate each centroid as the mean of all customers assigned to that cluster.
4. **Repeat:** Continue steps 2 and 3 until centroids stop moving significantly or the maximum number of iterations is reached.

### Step 4: Finding the Optimal Number of Clusters (k)
Because K-Means requires specifying $k$ in advance, two complementary evaluation techniques are used:

1. **Elbow Method (WCSS / Inertia):**
   Measures the **Within-Cluster Sum of Squares (WCSS)**—the sum of squared distances between each point and its assigned cluster centroid:

   $$\text{WCSS} = \sum_{i=1}^{k} \sum_{x \in C_i} \Vert{}x - \mu_i\Vert{}^2$$

   WCSS always decreases as $k$ increases. Plotting WCSS against $k$ reveals an **"elbow"** point where adding more clusters yields diminishing returns.

2. **Silhouette Score:**
   Measures how well each customer fits inside their assigned cluster compared to the nearest neighboring cluster, ranging from `-1` to `+1`:

   $$s = \frac{b - a}{\max(a, b)}$$

   - $a$: Average distance to other points in the **same** cluster (cohesion).
   - $b$: Average distance to points in the **nearest neighboring** cluster (separation).
   - A score closer to **`+1`** indicates dense, well-separated clusters; near **`0`** indicates overlapping clusters; negative values suggest misclassified points.

### Step 5: Model Training & Cluster Assignment
- Fit the final `KMeans` model using the optimal $k$ selected from the Elbow Method and Silhouette Score.
- Use `random_state` for reproducible results.
- Attach the predicted cluster label back to the original dataset (`Cluster`) so every customer record can be analyzed alongside `Age`, `Gender`, `Annual Income`, and `Spending Score`.

### Step 6: Visualization & Cluster Profiling
- Plot a 2D scatter plot of **Annual Income vs. Spending Score**, color-coded by cluster label, with **cluster centroids** highlighted.
- Compute aggregate statistics (average income, average spending score, customer count) per cluster to translate mathematical groupings into clear business personas.

---

## Business Insights & Marketing Strategy

Typical segment profiles discovered from mall customer clustering and how a retail team can act on them:

| Segment Profile | Income Level | Spending Score | Customer Persona | Recommended Marketing Action |
| :--- | :--- | :--- | :--- | :--- |
| **VIP / Champions** | High | High | Core loyal buyers | Exclusive early access, VIP loyalty tiers, premium bundles |
| **High-Potential / Careful** | High | Low | Affluent but price- or value-conscious | Personalized product recommendations, targeted incentives, brand-building campaigns |
| **Balanced / Mainstream** | Moderate | Moderate | Steady, predictable shoppers | Seasonal promotions, cross-selling, bundle discounts |
| **Impulsive / Value-Driven** | Low | High | Frequent spenders drawn to deals | Flash sales, coupon packs, limited-time offers |
| **Low Engagement** | Low | Low | Budget-constrained or inactive visitors | Low-cost email/SMS retention nudges, broad clearance awareness |

*(Note: Exact cluster numbering `0–4` and centroid coordinates will vary slightly depending on your `random_state` and run settings.)*

---

## Tech Stack

- **Language:** Python 3.x
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`KMeans`, `StandardScaler`, `silhouette_score`)
- **Data Visualization:** Matplotlib, Seaborn
- **Development Environment:** Jupyter Notebook

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/technicalabinesh/Mall-Customer-Segmentation-Using-K-Means-Clustering.git](https://github.com/technicalabinesh/Mall-Customer-Segmentation-Using-K-Means-Clustering.git)
   cd Mall-Customer-Segmentation-Using-K-Means-Clustering
   ```

2. **Install required packages:**
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn jupyter
   ```

3. **Launch the notebook:**
   ```bash
   jupyter notebook Mall_Customer_Clustering_KMeans.ipynb
   ```

4. **Run all cells** to reproduce the EDA plots, Elbow curve, Silhouette analysis, and final customer segment visualizations.

---

## Future Improvements

- **Algorithm Comparison:** Benchmark K-Means against **Hierarchical (Agglomerative) Clustering**, **DBSCAN**, and **Gaussian Mixture Models (GMM)**.
- **3D / Multi-Feature Clustering:** Include `Age` and encoded `Gender` to evaluate 3D/multi-dimensional segments using PCA or t-SNE for visualization.
- **BI Dashboard Integration:** Export the segmented dataset (`Mall_Customers_Segmented.csv`) into **Power BI** or **Tableau** for interactive executive filtering.
- **Deployment:** Wrap the trained scaler and K-Means model in a lightweight **Streamlit** web app to classify new customers in real time.

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
