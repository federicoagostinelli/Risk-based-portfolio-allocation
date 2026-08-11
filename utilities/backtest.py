import numpy as np
import pandas as pd


def _align_portfolios_and_returns(
    portfolios: pd.DataFrame,
    returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align a portfolio schedule with the return matrix on the common investable universe.

    Parameters:
        portfolios (pd.DataFrame): Portfolio weights indexed by rebalance date.
        returns (pd.DataFrame): Asset returns indexed by trading date.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The aligned portfolio and return matrices.
    """
    if portfolios.empty or portfolios.shape[1] == 0:
        raise ValueError("portfolios must contain at least one asset")

    overlapping_assets = portfolios.columns.intersection(returns.columns)
    if overlapping_assets.empty:
        raise ValueError("portfolios and returns must share at least one asset")

    aligned_portfolios = (
        portfolios.loc[:, overlapping_assets]
        .reindex(returns.index)
        .ffill() # Corrected from .bfill()
        .shift()
        .dropna(axis=0, how="all")
    )
    if aligned_portfolios.empty:
        raise ValueError(
            "portfolios and returns must overlap on at least one investable date"
        )

    aligned_returns = returns.loc[aligned_portfolios.index, overlapping_assets]

    return aligned_portfolios.fillna(0.0), aligned_returns


def portfolio_returns(
    portfolios: pd.DataFrame,
    returns: pd.DataFrame,
    transaction_costs: float = 0.0,
) -> pd.Series:
    """
    Compute the time series of realized portfolio returns from a rebalance schedule.

    Parameters:
        portfolios (pd.DataFrame): DataFrame where each column represents the weights of a
            portfolio over time (dates as index).
        returns (pd.DataFrame): DataFrame of asset returns (dates as index, assets as columns).
        transaction_costs (float): All-in transaction cost rate applied to one-way turnover
            (e.g. 0.001 = 10 bps). Defaults to 0.0.

    Returns:
        pd.Series: Series of realized portfolio returns over time.
    """
    aligned_portfolios, aligned_returns = _align_portfolios_and_returns(
        portfolios=portfolios,
        returns=returns,
    )

    gross_returns = aligned_portfolios.multiply(aligned_returns).sum(axis=1)

    if transaction_costs != 0.0:
        realized_turnover = turnover(
            portfolios=portfolios,
            returns=returns,
            include_initial=True,
        )
        transaction_cost_series = _align_turnover_to_return_dates(
            realized_turnover,
            gross_returns.index,
        )
        gross_returns -= transaction_cost_series * transaction_costs

    return gross_returns


def turnover(
    portfolios: pd.DataFrame,
    returns: pd.DataFrame | None = None,
    include_initial: bool = True,
) -> pd.Series:
    """
    Compute one-way turnover at each rebalance.

    When returns are supplied, turnover is measured against the pre-rebalance
    weights obtained by letting the previous target portfolio drift with asset
    returns. If returns are omitted, turnover falls back to target-to-target
    weight differences.
    """
    if portfolios.empty or portfolios.shape[1] == 0:
        raise ValueError("portfolios must contain at least one asset")

    portfolios = portfolios.copy()
    portfolios.index = pd.to_datetime(portfolios.index)
    portfolios = portfolios.sort_index().fillna(0.0)

    if returns is None:
        turnover_series = portfolios.diff().abs().sum(axis=1)
        if include_initial:
            turnover_series.iloc[0] = portfolios.iloc[0].abs().sum()
        else:
            turnover_series = turnover_series.iloc[1:]
        return turnover_series.replace(0, np.nan).dropna()

    returns = returns.copy()
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()

    overlapping_assets = portfolios.columns.intersection(returns.columns)
    if overlapping_assets.empty:
        raise ValueError("portfolios and returns must share at least one asset")

    portfolios = portfolios.loc[:, overlapping_assets]
    returns = returns.loc[:, overlapping_assets].fillna(0.0)

    turnover_values: dict[pd.Timestamp, float] = {}
    previous_date: pd.Timestamp | None = None
    previous_weights: pd.Series | None = None

    for rebalance_date, target_weights in portfolios.iterrows():
        target_weights = target_weights.fillna(0.0)

        if previous_weights is None:
            if include_initial:
                turnover_values[rebalance_date] = target_weights.abs().sum()
        else:
            period_returns = returns.loc[
                (returns.index > previous_date) & (returns.index <= rebalance_date)
            ]
            cumulative_returns = (1.0 + period_returns).prod(axis=0)
            drifted_values = previous_weights * cumulative_returns
            portfolio_value = drifted_values.sum()
            if np.isclose(portfolio_value, 0.0):
                pre_rebalance_weights = previous_weights
            else:
                pre_rebalance_weights = drifted_values / portfolio_value

            turnover_values[rebalance_date] = (
                target_weights - pre_rebalance_weights
            ).abs().sum()

        previous_date = rebalance_date
        previous_weights = target_weights

    return pd.Series(turnover_values, dtype=float).replace(0, np.nan).dropna()


def _align_turnover_to_return_dates(
    turnover_series: pd.Series,
    returns_index: pd.Index,
) -> pd.Series:
    costs = pd.Series(0.0, index=returns_index)
    returns_index = pd.DatetimeIndex(returns_index)

    for rebalance_date, turnover_value in turnover_series.items():
        next_dates = returns_index[returns_index > pd.Timestamp(rebalance_date)]
        if len(next_dates) > 0:
            costs.loc[next_dates[0]] += turnover_value

    return costs


def backtest(
    portfolios: pd.DataFrame,
    returns: pd.DataFrame,
    transaction_costs: float = 0.0,
) -> pd.Series:
    """
    Compute cumulative portfolio performance from a rebalance schedule.

    Parameters:
        portfolios (pd.DataFrame): DataFrame where each column represents the weights of a
            portfolio over time (dates as index).
        returns (pd.DataFrame): DataFrame of asset returns (dates as index, assets as columns).
        transaction_costs (float): All-in transaction cost rate applied to one-way turnover
            (e.g. 0.001 = 10 bps). Defaults to 0.0.

    Returns:
        pd.Series: Series representing the cumulative returns of the portfolios over time.
    """
    return (
        portfolio_returns(
            portfolios=portfolios,
            returns=returns,
            transaction_costs=transaction_costs,
        )
        .add(1)
        .cumprod()
    )
