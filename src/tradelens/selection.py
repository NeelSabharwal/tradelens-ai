"""Select parameters by validation Sharpe at the configured base cost."""

import pandas as pd

from tradelens import guard


def select_params(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return the best finite validation Sharpe at base cost for each pattern and symbol."""
    settings = cfg["backtest"]
    if settings["selection_split"] != "val":
        raise ValueError("selection_split must be 'val'.")
    if table["split"].isin(guard.SEALED_SPLITS).any():
        raise guard.SealedSplitError("Parameter selection received rows from a sealed split.")

    candidates = table.loc[
        table["split"].eq("val") & table["cost_bps"].eq(settings["base_cost_bps"])
    ]
    if candidates.empty:
        raise ValueError("No rows match the configured selection split and base cost.")

    infinity = float("inf")
    finite = candidates["sharpe"].between(-infinity, infinity, inclusive="neither")
    ranked = candidates.loc[finite].sort_values(
        ["pattern", "symbol", "sharpe", "grid_index", "params_id"],
        ascending=[True, True, False, True, True],
    )
    winners = ranked.drop_duplicates(subset=["pattern", "symbol"])
    return (
        winners[["pattern", "symbol", "params_id", "grid_index", "sharpe"]]
        .rename(columns={"sharpe": "val_sharpe"})
        .reset_index(drop=True)
    )
