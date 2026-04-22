"""CVXPY mean-variance optimization with sector-neutral constraint.

max_w  mu^T w  -  (lambda/2) w^T Sigma w
s.t.   1^T w = 0                   (dollar neutral)
       sum_{i in s} w_i = 0  for each sector s  (sector neutral)
       -w_max <= w_i <= w_max
       ||w||_1 <= gross   (gross exposure cap)

The combined score (z-scored SUE + FinBERT sentiment) is used as the expected
return proxy ``mu``. ``Sigma`` is a shrunk sample covariance on recent CRSP
returns.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd


def shrink_cov(returns: pd.DataFrame, shrink: float = 0.2) -> np.ndarray:
    """Ledoit-style shrinkage toward diagonal target."""
    S = returns.cov().values
    T = np.diag(np.diag(S))
    return (1 - shrink) * S + shrink * T


def solve_mv(
    mu: np.ndarray,
    Sigma: np.ndarray,
    sectors: np.ndarray,
    lam: float = 10.0,
    w_max: float = 0.03,
    gross: float = 2.0,
) -> np.ndarray:
    n = len(mu)
    w = cp.Variable(n)
    constraints = [
        cp.sum(w) == 0,
        cp.norm(w, 1) <= gross,
        w <= w_max,
        w >= -w_max,
    ]
    # sector-neutral
    for s in np.unique(sectors):
        mask = (sectors == s).astype(float)
        constraints.append(mask @ w == 0)

    objective = cp.Maximize(mu @ w - 0.5 * lam * cp.quad_form(w, cp.psd_wrap(Sigma)))
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        raise RuntimeError(f"CVXPY failed: status={prob.status}")
    return np.asarray(w.value).ravel()


def optimize_signal_weights(
    r_sue: pd.Series,
    r_sent: pd.Series,
    lam: float = 5.0,
    long_only: bool = True,
) -> tuple[float, float]:
    """Solve a 2-asset mean-variance problem over the SUE vs. sentiment
    strategy return series to pick convex weights (w_sue, w_sent) that sum
    to 1. Long-only by default so the optimiser cannot flip a signal's sign.

        max  mu^T w  -  (lam/2) w^T Sigma w
        s.t. 1^T w = 1,  w >= 0  (if long_only)

    Inputs are aligned on their index; NaN rows dropped.
    """
    df = pd.concat([r_sue.rename("sue"), r_sent.rename("sent")], axis=1).dropna()
    if len(df) < 20:
        # not enough training data — fall back to equal weights
        return 0.5, 0.5
    mu = df.mean().values * 252.0
    Sigma = df.cov().values * 252.0
    w = cp.Variable(2)
    cons = [cp.sum(w) == 1]
    if long_only:
        cons.append(w >= 0)
    prob = cp.Problem(
        cp.Maximize(mu @ w - 0.5 * lam * cp.quad_form(w, cp.psd_wrap(Sigma))), cons
    )
    prob.solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        return 0.5, 0.5
    return float(w.value[0]), float(w.value[1])


def build_weights_panel(
    signal: pd.DataFrame,
    returns_panel: pd.DataFrame,
    sic_map: pd.DataFrame,
    lookback: int = 120,
) -> pd.DataFrame:
    """Monthly rebalanced weights using CVXPY MV optimizer.

    signal : DataFrame indexed by (date, ticker) with column ``score``.
    returns_panel : wide DataFrame (date x ticker) of daily returns.
    sic_map : DataFrame [ticker, sic] (take 2-digit SIC as sector).
    """
    signal = signal.copy()
    signal["sector"] = signal.index.get_level_values("ticker").map(
        sic_map.set_index("ticker")["sic"].astype(str).str[:2].to_dict()
    )
    signal["sector"] = signal["sector"].fillna("ZZ")

    out = []
    for dt in sorted(signal.index.get_level_values("date").unique()):
        snap = signal.loc[dt]
        tickers = [t for t in snap.index if t in returns_panel.columns]
        if len(tickers) < 30:
            continue
        hist = returns_panel[tickers].loc[:dt].tail(lookback).dropna(how="all", axis=1)
        tickers = list(hist.columns)
        snap = snap.loc[tickers]
        mu = snap["score"].values.astype(float)
        Sigma = shrink_cov(hist.fillna(0.0))
        sectors = snap["sector"].values
        try:
            w = solve_mv(mu, Sigma, sectors)
        except Exception as e:  # noqa: BLE001
            print(f"[optim] {dt.date()} skipped: {e}")
            continue
        out.append(
            pd.DataFrame({"date": dt, "ticker": tickers, "weight": w})
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
