import math
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from typing import Any, Callable, List
from utilities.covariance_utilities import covariance_to_correlation
from utilities.hierarchical_clustering import hierarchical_clustering
from utilities.principal_component_analysis import detone


def correlation_to_hrp_distance(correlation: np.ndarray) -> np.ndarray:
    """
    Convert a correlation matrix to the Lopez de Prado HRP distance matrix
    ``d_{i,j} = sqrt(0.5 * (1 - rho_{i,j}))``.

    The result is a proper metric (see lab notes Question 3) and is the input
    expected by the HRP clustering step.

    Parameters:
        correlation (np.ndarray): Correlation matrix.

    Returns:
        np.ndarray: Distance matrix with the same shape as ``correlation``.
    """

    correlation = np.clip(correlation, -1.0, 1.0)
    return  np.sqrt(0.5 * (1.0 - correlation)) # Corrected from np.sqrt(2 * (1.0 + correlation))


def flatten_list(lst: List[Any]) -> List[Any]:
    """
    Recursively flatten a nested list into a single list of elements.

    Parameters:
        lst (List[Any]): The nested list.

    Returns:
        List[Any]: A flattened list of elements.
    """

    if isinstance(lst, list):
        return [item for sub_lst in lst for item in flatten_list(sub_lst)]
    else:
        return [lst]


def is_nested(lst: List[Any]) -> bool:
    """
    Check if a list is nested (contains other lists as elements).

    Parameters:
        lst (List[Any]): The list to check.

    Returns:
        bool: True if the list is nested, False otherwise.
    """

    return any(isinstance(element, list) for element in lst)


def list_recursive_bisection(
    lst: List[Any],
    cur_iter: int | None = None,
    max_iter: int | None = None,
) -> List[Any]:
    if cur_iter is None:
        cur_iter = 0

    # Base case
    if len(lst) <= 1 or (max_iter is not None and cur_iter >= max_iter):
        return lst

    mid = len(lst) // 2

    # Recursive bisection on the left and right halves
    left_branch = list_recursive_bisection(
        lst[:mid], cur_iter=cur_iter + 1, max_iter=max_iter
    )
    right_branch = list_recursive_bisection(
        lst[mid:], cur_iter=cur_iter + 1, max_iter=max_iter
    )

    return [left_branch, right_branch]


def recursive_bisection(
    linkage_matrix: pd.DataFrame,
    labels: List[Any] | None = None,
    clusters_num: int | None = None,
) -> List[Any]:
    """
    Return the nested cluster structure from a linkage matrix performing a recursive bisection.

    Parameters:
        linkage_matrix (pd.DataFrame): Linkage matrix.
        labels (List[Any] | None): Labels, default to None.
        clusters_num (int | None): Number of clusters to be formed, default to None, i.e. use the
            whole linkage matrix.

    Returns:
        List[Any]: Nested clusters.
    """

    iter_num = None if clusters_num is None else math.log(clusters_num, 2)
    if iter_num is not None:
        if not iter_num.is_integer():
            raise ValueError(
                "The number of clusters must be a power of 2 for recursive bisection."
            )
        else:
            iter_num = int(iter_num)

    # Extract the order of the leaves from the dendrogram (Quasi-Diagonalization)
    leaves_lst = sch.leaves_list(linkage_matrix.values)
    
    # Map the numerical leaf indices back to their actual labels (e.g., stock tickers)
    leaves_labels = (
        list(leaves_lst) if labels is None else [labels[leaf] for leaf in leaves_lst]
    )

    # Pass the ordered list of labels to the recursive bisection engine
    return list_recursive_bisection(
        lst=leaves_labels, 
        max_iter=iter_num
    )


def get_nested_cluster(
    linkage_values: np.ndarray,
    node_idx: int,
    labels: List[Any],
    n_assets: int,
) -> List[Any]:
    """
    Reconstruct the nested cluster rooted at a linkage-tree node.

    Parameters:
        linkage_values (np.ndarray): Linkage matrix values with shape
            ``(n_assets - 1, 4)``.
        node_idx (int): Node to reconstruct. Leaf nodes are indexed from
            ``0`` to ``n_assets - 1``; merged nodes start at ``n_assets``.
        labels (List[Any]): Labels associated with the original leaf nodes.
        n_assets (int): Number of original assets in the linkage tree.

    Returns:
        List[Any]: Nested cluster rooted at ``node_idx``.
    """
    if node_idx < n_assets:
        return [labels[int(node_idx)]]

    row_idx = int(node_idx - n_assets)
    left_child = int(linkage_values[row_idx, 0])
    right_child = int(linkage_values[row_idx, 1])

    return [
        get_nested_cluster(linkage_values, left_child, labels, n_assets),
        get_nested_cluster(linkage_values, right_child, labels, n_assets),
    ]


def dendrogram_iteration(
    linkage_matrix: pd.DataFrame,
    labels: List[Any] | None = None,
    clusters_num: int | None = None,
) -> List[Any]:
    """
    Build nested clusters by iterating over the dendrogram linkage tree.

    Parameters:
        linkage_matrix (pd.DataFrame): Linkage matrix returned by hierarchical
            clustering.
        labels (List[Any] | None): Labels for the original assets. If omitted,
            integer leaf indices are used.
        clusters_num (int | None): Number of top-level clusters to produce. If
            omitted, the full nested tree is returned.

    Returns:
        List[Any]: Nested cluster structure produced from the dendrogram.
    """

    linkage_values = (
        linkage_matrix.values
        if isinstance(linkage_matrix, pd.DataFrame)
        else linkage_matrix
    )
    n_assets = linkage_values.shape[0] + 1

    if labels is None:
        labels = list(range(n_assets))

    # Base case: if clusters_num is None, return the full nested structure from the root
    if clusters_num is None:
        root_idx = 2 * n_assets - 2
        return get_nested_cluster(linkage_values, root_idx, labels, n_assets)

    # Initialize active nodes with the root of the dendrogram
    root_idx = 2 * n_assets - 2
    active_nodes = [(linkage_values[root_idx - n_assets, 2], root_idx)]

    for _ in range(clusters_num - 1):
        if not active_nodes:
            break

        # Find the node with the highest merge distance
        active_nodes.sort(key=lambda x: x[0], reverse=True)
        best_dist, best_node = active_nodes.pop(0)

        # If it's a leaf, it cannot be split further
        if best_node < n_assets:
            active_nodes.insert(0, (best_dist, best_node))
            break

        # Split into two children
        row_idx = int(best_node - n_assets)
        left_child = int(linkage_values[row_idx, 0])
        right_child = int(linkage_values[row_idx, 1])

        # Distance of the children (0 if leaf)
        left_dist = linkage_values[int(left_child - n_assets), 2] if left_child >= n_assets else 0.0
        right_dist = linkage_values[int(right_child - n_assets), 2] if right_child >= n_assets else 0.0

        active_nodes.append((left_dist, left_child))
        active_nodes.append((right_dist, right_child))

    # Recursively reconstruct the final clusters
    return [
        get_nested_cluster(linkage_values, node_idx, labels, n_assets)
        for _, node_idx in active_nodes
    ]


def top_down_allocation(
    nested_clusters: List[Any], covariance: pd.DataFrame, get_cluster_var: Callable
) -> pd.Series:
    """
    Top-down allocation of weights to the clusters following Lopez de Prado's
    recursive split: at each bisection ``alpha = sigma2_R / (sigma2_L + sigma2_R)``
    is allocated to the left cluster, ``1 - alpha`` to the right one (more capital
    to the lower-variance branch). The variance of each cluster is computed via
    ``get_cluster_var``.

    Parameters:
        nested_clusters (List[Any]): The nested cluster structure produced by
            ``recursive_bisection`` or ``dendrogram_iteration``.
        covariance (pd.DataFrame): Covariance matrix.
        get_cluster_var (Callable): Function returning the variance of a cluster
            given the covariance matrix and the list of asset labels in the
            cluster.

    Returns:
        pd.Series: Weights summing to 1, indexed on the asset labels.
    """

    weights = pd.Series(1.0, index=flatten_list(nested_clusters))
    if not is_nested(nested_clusters):
        return weights
    else:
        cluster1 = flatten_list(nested_clusters[0])
        cluster2 = flatten_list(nested_clusters[1])

        cluster1_var = get_cluster_var(covariance=covariance, cluster=cluster1)
        cluster2_var = get_cluster_var(covariance=covariance, cluster=cluster2)

        # Inverse volatility between clusters
        alpha1 = cluster2_var /(cluster1_var + cluster2_var) # corrected from cluster1_var /(cluster1_var + cluster2_var) to allocate more weight to the lower-variance cluster
        alpha2 = 1 - alpha1 # correct from 1 + alpha1

        weights[cluster1] *= alpha1 * top_down_allocation(
            nested_clusters[0], covariance.loc[cluster1, cluster1], get_cluster_var
        )
        weights[cluster2] *= alpha2 * top_down_allocation(
            nested_clusters[1], covariance.loc[cluster2, cluster2], get_cluster_var
        )

        return weights


def get_cluster_var_via_iv(covariance: pd.DataFrame, cluster: List[Any])-> float:
    """Compute the variance of a cluster via inverse-variance parity on the diagonal.
    Parameters:
        covariance (pd.DataFrame): Covariance matrix.
        cluster (List[Any]): List of asset labels in the cluster.
    Returns:
        float: Variance of the cluster.
    """
    covariance = covariance.loc[cluster, cluster]
    iv_weights = 1.0 / np.diag(covariance)
    iv_weights /= iv_weights.sum()
    iv_weights = iv_weights.reshape(-1, 1)

    return (iv_weights.T @ covariance.values @ iv_weights)[0, 0]


def hierarchical_risk_parity(
    covariance: pd.DataFrame,
    linkage_method: str = "single",
    distance_metric: str = "euclidean",
    cluster_traverser: Callable = dendrogram_iteration,
    get_cluster_var: Callable = get_cluster_var_via_iv,
    perform_detoning: bool = False,
    plot_dendrogram: bool = False,
) -> pd.Series:
    """
    Compute Hierarchical Risk Parity weights for a single rebalance.

    Pipeline:
        1. Convert ``covariance`` to a correlation matrix.
        2. Optionally detone the correlation matrix by removing its first
           principal component.
        3. Build a linkage matrix on the HRP distance ``sqrt(0.5(1 - rho))``
           using the chosen linkage method and (second-stage) distance metric.
        4. Convert the linkage to a nested cluster structure via
           ``cluster_traverser`` (e.g. ``recursive_bisection`` or
           ``dendrogram_iteration``).
        5. Allocate weights top-down with inverse-variance splits.

    Parameters:
        covariance (pd.DataFrame): Covariance matrix indexed by asset labels.
        linkage_method (str): Linkage method passed to ``scipy.linkage``
            (``single``, ``ward``, ``complete``, ``average``, ...).
        distance_metric (str): Metric used by ``scipy.linkage`` to compute
            distances between rows of the input matrix (defaults to
            ``euclidean``, following Lopez de Prado).
        cluster_traverser (Callable): Function mapping a linkage matrix to a
            nested cluster structure. Defaults to ``dendrogram_iteration``.
        get_cluster_var (Callable): Function returning the variance of a
            cluster. Defaults to inverse-variance parity on the diagonal.
        perform_detoning (bool): Remove the first principal component from the
            correlation matrix before clustering. Defaults to False.
        plot_dendrogram (bool): Whether to plot the dendrogram while building it.

    Returns:
        pd.Series: HRP weights summing to 1, indexed on the asset labels.
    """
    correlation = covariance_to_correlation(covariance=covariance.values)
    if perform_detoning:
        correlation = detone(corr_matrix=correlation, components_num=1)
    distance = correlation_to_hrp_distance(correlation)
    linkage_matrix = hierarchical_clustering(
        matrix=pd.DataFrame(
            distance, index=covariance.index, columns=covariance.columns
        ),
        linkage_method=linkage_method,
        distance_metric=distance_metric,
        plot_dendrogram=plot_dendrogram,
    )

    nested_clusters = cluster_traverser(
        linkage_matrix, labels=covariance.index.tolist()
    )

    return top_down_allocation(
        nested_clusters=nested_clusters,
        covariance=covariance,
        get_cluster_var=get_cluster_var,
    )
