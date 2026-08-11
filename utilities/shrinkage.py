from typing import Any, Dict

import numpy as np
import pandas as pd


def _centered_returns_and_cov(
    returns: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Returns
    -------
    Y : np.ndarray
        Centered returns, shape (T, N).
    S : np.ndarray
        Sample covariance matrix with denominator T, shape (N, N).
    cov_df : pd.DataFrame
        Sample covariance as a DataFrame.
    """
    X = returns.to_numpy(dtype=float)
    Y = X - X.mean(axis=0, keepdims=True)
    T = Y.shape[0]
    S = (Y.T @ Y) / T

    cov_df = pd.DataFrame(
        S,
        index=returns.columns,
        columns=returns.columns,
    )
    return Y, S, cov_df


def constant_corr_shrinkage(
    returns: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Constant-correlation shrinkage estimator following Ledoit-Wolf.

    Parameters
    ----------
    returns : pd.DataFrame
        Returns matrix of shape (T, N), where T is the number of observations
        and N is the number of assets.

    Returns
    -------
    Dict[str, Any]
        {
            "target": pd.DataFrame,
            "intensity": float,
            "sample_cov": pd.DataFrame,
            "shrunk_cov": pd.DataFrame,
        }
    """
    Y, S, cov_matrix = _centered_returns_and_cov(returns)
    T, N = Y.shape

    variances = np.diag(S)
    std_devs = np.sqrt(variances)
    std_outer = np.outer(std_devs, std_devs)

    with np.errstate(divide="ignore", invalid="ignore"):
        corr_matrix = np.divide(
            S,
            std_outer,
            out=np.zeros_like(S, dtype=float),
            where=std_outer > 0,
        )

    upper_idx = np.triu_indices(N, k=1)
    avg_corr = corr_matrix[upper_idx].mean()

    F = avg_corr * std_outer
    np.fill_diagonal(F, variances)

    target = pd.DataFrame(F, index=returns.columns, columns=returns.columns)

    # pi-hat
    outer_prods = Y[:, :, None] * Y[:, None, :]
    diffs = outer_prods - S
    pi_hat = np.sum(diffs**2) / T

    # rho-hat
    diag_terms = Y**2 - variances
    rho_diag = np.sum(diag_terms**2) / T

    Y2_i = (Y**2)[:, :, None]
    Y2_j = (Y**2)[:, None, :]

    s_ii = variances[:, None]
    s_jj = variances[None, :]

    theta_ii_ij = np.sum((Y2_i - s_ii) * diffs, axis=0) / T
    theta_jj_ij = np.sum((Y2_j - s_jj) * diffs, axis=0) / T

    with np.errstate(divide="ignore", invalid="ignore"):
        sqrt_sjj_over_sii = np.divide(
            std_devs[None, :],
            std_devs[:, None],
            out=np.zeros((N, N), dtype=float),
            where=std_devs[:, None] > 0,
        )
        sqrt_sii_over_sjj = np.divide(
            std_devs[:, None],
            std_devs[None, :],
            out=np.zeros((N, N), dtype=float),
            where=std_devs[None, :] > 0,
        )

    rho_off_matrix = (avg_corr / 2.0) * (
        sqrt_sjj_over_sii * theta_ii_ij
        + sqrt_sii_over_sjj * theta_jj_ij
    )
    np.fill_diagonal(rho_off_matrix, 0.0)

    rho_hat = rho_diag + np.sum(rho_off_matrix)

    gamma_hat = np.sum((F - S) ** 2)

    if gamma_hat <= 0:
        intensity = 0.0
    else:
        kappa = (pi_hat - rho_hat) / gamma_hat
        intensity = float(np.clip(kappa / T, 0.0, 1.0)) # Here the division by T was missing

    shrunk_cov = (1.0 - intensity) * cov_matrix + intensity * target # Corrected from cov_matrix + target

    return {
        "target": target,
        "intensity": intensity,
        "sample_cov": cov_matrix,
        "shrunk_cov": shrunk_cov,
    }


def market_factor_shrinkage(
    returns: pd.DataFrame,
    market_returns: pd.Series,
) -> Dict[str, Any]:
    """
    Market-factor shrinkage estimator following Ledoit-Wolf.

    Parameters
    ----------
    returns : pd.DataFrame
        Returns matrix of shape (T, N), where T is the number of observations
        and N is the number of assets.
    market_returns : pd.Series
        Market return series of shape (T,).

    Returns
    -------
    Dict[str, Any]
        {
            "target": pd.DataFrame,
            "intensity": float,
            "sample_cov": pd.DataFrame,
            "shrunk_cov": pd.DataFrame,
        }
    """
    aligned_data = pd.concat([returns, market_returns.rename("market")], axis=1, join="inner")
    returns_aligned = aligned_data.iloc[:, :-1]
    market_aligned = aligned_data.iloc[:, -1]

    Y, S, cov_matrix = _centered_returns_and_cov(returns_aligned)
    m = market_aligned.to_numpy(dtype=float)
    m = m - m.mean()

    T, N = Y.shape

    market_variance = np.mean(m**2)

    # beta_i = Cov(r_i, m) / Var(m)
    cov_with_market = (Y.T @ m) / T
    if market_variance <= 0:
        betas = np.zeros(N, dtype=float)
    else:
        betas = cov_with_market / market_variance

    asset_variances = np.diag(S)
    residual_variances = asset_variances - (betas**2) * market_variance
    residual_variances = np.maximum(residual_variances, 1e-8)

    beta_outer = np.outer(betas, betas)
    F = market_variance * beta_outer + np.diag(residual_variances)

    target = pd.DataFrame(
        F,
        index=returns_aligned.columns,
        columns=returns_aligned.columns,
    )

    # pi-hat
    outer_prods = Y[:, :, None] * Y[:, None, :]
    diffs = outer_prods - S
    pi_hat = np.sum(diffs**2) / T

    # rho-hat diagonal part
    diag_terms = Y**2 - asset_variances
    rho_diag = np.sum(diag_terms**2) / T

    # rho-hat off-diagonal part, vectorized
    # term1[t, i, j] = y_t[i] * beta[j]
    term1 = Y[:, :, None] * betas[None, None, :]
    # term2[t, i, j] = beta[i] * y_t[j]
    term2 = betas[None, :, None] * Y[:, None, :]
    # beta_outer[None, :, :] * m[:, None, None] = beta[i] beta[j] m_t
    aux = term1 + term2 - beta_outer[None, :, :] * m[:, None, None]

    off_diag_terms = aux * m[:, None, None] * outer_prods - F[None, :, :] * S[None, :, :]

    off_diag_mask = ~np.eye(N, dtype=bool)
    rho_off = off_diag_terms[:, off_diag_mask].sum() / T

    rho_hat = rho_diag + rho_off

    gamma_hat = np.sum((F - S) ** 2)

    if gamma_hat <= 0:
        intensity = 0.0
    else:
        kappa = (pi_hat - rho_hat) / gamma_hat
        intensity = float(np.clip(kappa / T, 0.0, 1.0))

    shrunk_cov = (1.0 - intensity) * cov_matrix + intensity * target # Corrected from intensity * cov_matrix + (1.0 - intensity) * target

    return {
        "target": target,
        "intensity": intensity,
        "sample_cov": cov_matrix,
        "shrunk_cov": shrunk_cov,
    }