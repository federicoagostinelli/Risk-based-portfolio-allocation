# Risk-Based Asset Allocation: ERC & HRP

## Overview
This repository contains a comprehensive quantitative research engine for building and backtesting risk-based portfolio allocation strategies. Unlike traditional Mean-Variance Optimization (MVO), which is notoriously highly sensitive to expected return estimation errors, this project focuses entirely on the covariance and correlation structure of asset returns. 

The analysis implements and compares an **Equal Risk Contribution (ERC)** portfolio against the machine-learning-inspired **Hierarchical Risk Parity (HRP)** strategy, evaluating their robustness across different market regimes and covariance estimators.

## Key Features & Methodology
The allocation engine features a highly modular pipeline spanning matrix estimation, network clustering, and backtesting:

* **Covariance Matrix Estimation:** 
  * Implementation of standard Sample Covariance.
  * **Ledoit-Wolf Shrinkage:** Both Constant-Correlation and Single-Factor (Market) shrinkage estimators to handle empirical noise in financial datasets.
* **Equal Risk Contribution (ERC):**
  * Custom non-linear optimizer to numericaly solve for risk parity constraints ($PCR_i = 1/N$).
  * Proof of equivalence between ERC and Naive Inverse-Volatility under diagonalized covariance conditions.
* **Hierarchical Risk Parity (HRP) Pipeline:**
  * **Correlation Detoning:** Removing the first Principal Component (PCA) to strip out the dominant market factor, revealing the true underlying sectoral and idiosyncratic clusters.
  * **Agglomerative Clustering:** Testing various linkage methods (Ward, Single, Complete, Average) and Euclidean distance metrics.
  * **Tree Traversal & Volatility Allocation:** Implementation of both *Recursive Bisection* (standard Lopez de Prado approach) and *Dendrogram Iteration* to distribute capital inversely to cluster variance.
* **Structural Stability Metrics:**
  * Use of the **Rand Index** to measure the month-to-month topological stability of the clustering trees.
  * **Herfindahl-Hirschman Index (HHI)** for cross-sectional weight concentration analysis.

## Tech Stack
* **Python** (Core computational engine)
* **SciPy** (`scipy.cluster.hierarchy` for dendrograms and linkage, `scipy.optimize` for ERC numerical solutions)
* **Scikit-Learn** (`sklearn.metrics.rand_score` for cluster stability tracking)
* **NumPy / Pandas** (Vectorized backtesting and rolling window calculations)
* **Matplotlib** (Dendrogram visualization and quasi-diagonalized matrix heatmaps)

## Dataset & Backtest Mechanics
* **Universe:** Euro Stoxx 50 equity constituents.
* **Window:** Monthly rebalancing using a 2-year (504 trading days) rolling estimation window.
* **Metrics:** Cumulative returns, 63-day EWMA Realized Volatility, Drawdowns, and One-way Turnover.

## Key Findings
1. **The Shrinkage Effect:** With an estimation window significantly larger than the asset universe ($T \gg N$), the sample covariance matrix is well-conditioned. Consequently, Ledoit-Wolf shrinkage algorithms assign an intensity parameter near zero ($\delta \approx 0$), proving that risk-based methods (unlike MVO matrix inversion) do not artificially amplify noise.
2. **Topological Instability of HRP:** While ERC allocations are smoothly continuous and robust to estimation tweaks, HRP exhibits topological fragility. Small perturbations in covariance can alter binary tree merges, leading to distinct allocation shifts.
3. **Detoning Unlocks Structure:** Removing the dominant market mode (PCA detoning) creates deeply separated, balanced dendrograms, significantly improving cluster stability (higher Rand Index).
4. **Performance vs. Turnover Trade-off:** HRP demonstrates a superior risk-adjusted profile and shallower maximum drawdowns during stress events (e.g., Q1 2020) compared to ERC. However, its high natural turnover requires explicit transaction cost penalization to be viable in live trading environments.
