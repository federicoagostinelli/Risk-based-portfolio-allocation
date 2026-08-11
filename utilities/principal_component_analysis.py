import numpy as np
import pandas as pd
from utilities.covariance_utilities import covariance_to_correlation


def principal_component_analysis(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Given a matrix, returns the eigenvalues vector and the eigenvectors matrix.
    """

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # Sorting from greatest to lowest the eigenvalues and the eigenvectors
    sort_indices = eigenvalues.argsort()[::-1]

    return eigenvalues[sort_indices], eigenvectors[:, sort_indices]


def detone(corr_matrix: np.ndarray, components_num: int = 1) -> np.ndarray:
    """
    Remove components_num principal components from an input matrix.

    Parameters:
        corr_matrix (np.ndarray): Correlation matrix to be detoned.
        components_num (int): Components number to remove, default to one.

    Returns:
        np.ndarray: Detoned correlation matrix.
    """

    # Eigendecomposition of the correlation matrix
    eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)
    
    # Sorting eigenvalues and eigenvectors in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Select the top components_num eigenvectors and their corresponding eigenvalues
    eigenvectors_to_remove = eigenvectors[:, :components_num]      # shape (N, components_num)
    eigenvalues_to_remove = np.diag(eigenvalues[:components_num])  # shape (components_num, components_num)
    
    # Remove the market component: C̃ = C - U_m · Λ_m · U_m^T
    market_component = eigenvectors_to_remove @ eigenvalues_to_remove @ eigenvectors_to_remove.T
    detoned_corr = corr_matrix - market_component
    
    # Rescale the diagonal to 1 (as required by the notes)
    diag_sqrt = np.sqrt(np.diag(detoned_corr))
    detoned_corr = detoned_corr / np.outer(diag_sqrt, diag_sqrt)
    
    # Clamp for numerical stability and ensure the diagonal is exactly 1
    np.clip(detoned_corr, -1.0, 1.0, out=detoned_corr)
    np.fill_diagonal(detoned_corr, 1.0)
    
    return detoned_corr


def align_eigenvectors_to_previous(
    current_eig_vecs: pd.DataFrame,
    previous_eig_vecs: pd.DataFrame | None,
) -> pd.DataFrame:
    """Align the signs of the current eigenvectors to the previous ones based on their similarity.
    Parameters:
        current_eig_vecs (pd.DataFrame): Current eigenvectors with assets as index and PCs as columns.
        previous_eig_vecs (pd.DataFrame | None): Previous eigenvectors to align to, or None if no previous.
    Returns:
        pd.DataFrame: Aligned current eigenvectors.
    """
    aligned = current_eig_vecs.copy()

    if previous_eig_vecs is None:
        if aligned.iloc[:, 0].sum() < 0:
            aligned.iloc[:, 0] *= -1
        return aligned

    common_assets = aligned.index.intersection(previous_eig_vecs.index)
    components_num = min(
        len(common_assets),
        aligned.shape[1],
        previous_eig_vecs.shape[1],
    )
    for pc in range(components_num):
        similarity = float(
            aligned.loc[common_assets, pc].dot(previous_eig_vecs.loc[common_assets, pc])
        )
        if similarity < 0:
            aligned.iloc[:, pc] *= -1

    return aligned


def pca_denoise_covariance(
    cov_matrix: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Denoise a covariance matrix by keeping k signal eigenvalues and averaging the rest.

    Args:
        cov_matrix: Sample covariance matrix (N x N).
        k: Number of principal components to retain as signal.

    Returns:
        Denoised covariance matrix and its eigenvalues (sorted descending).
    """
    eig_vals, eig_vecs = principal_component_analysis(cov_matrix)
    noise_avg = np.mean(eig_vals[k:])
    denoised_eig_vals = np.concatenate(
        [eig_vals[:k], np.full(len(eig_vals) - k, noise_avg)]
    )
    denoised_cov = (eig_vecs * denoised_eig_vals) @ eig_vecs.T
    return denoised_cov, denoised_eig_vals
