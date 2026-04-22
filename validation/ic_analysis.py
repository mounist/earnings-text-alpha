"""Rank-IC (Spearman) analysis at multiple horizons with bootstrap CIs.

For each event row with columns [ticker, event_date, signal], compute the
cumulative forward return over H trading days from CRSP, then the per-date
cross-sectional Spearman rank correlation between signal and forward return.
The time-series average (and bootstrap CI) of these daily cross-sectional
rank correlations is the rank-IC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from config import BOOTSTRAP_CI, BOOTSTRAP_ITERS, IC_HORIZONS_DAYS, SEED


def forward_returns(crsp: pd.DataFrame, horizons: dict[str, int] = IC_HORIZONS_DAYS) -> pd.DataFrame:
    """For each (cusip8, date), compute forward cumulative returns for each horizon.

    Returns long DataFrame with columns [cusip8, date, h_name, fwd_ret].
    """
    df = crsp[["cusip8", "date", "ret"]].dropna().copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["cusip8", "date"]).reset_index(drop=True)
    log_ret = np.log1p(df["ret"].astype(float).values)

    # Build group boundaries once for vectorised per-cusip rolling sums.
    cusip_ids = df["cusip8"].values
    n = len(df)
    # starts of groups: positions where cusip changes
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = cusip_ids[1:] != cusip_ids[:-1]
    group_start = np.where(change)[0]
    group_end = np.append(group_start[1:], n)  # exclusive

    out_parts = []
    for name, H in horizons.items():
        fwd_log = np.full(n, np.nan)
        for s, e in zip(group_start, group_end):
            if e - s < H + 1:
                continue
            lr = log_ret[s:e]
            # cumulative window sum of log returns (length H) starting at t+1
            csum = np.concatenate([[0.0], np.cumsum(lr)])
            # window t+1..t+H sum = csum[i+1+H] - csum[i+1]  for i=0..(e-s)-1-H
            win = csum[1 + H :] - csum[1 : 1 + (e - s) - H]
            fwd_log[s : s + len(win)] = win
        part = df[["cusip8", "date"]].copy()
        part["fwd_ret"] = np.expm1(fwd_log)
        part["h_name"] = name
        out_parts.append(part.dropna(subset=["fwd_ret"]))

    return pd.concat(out_parts, ignore_index=True)


def attach_forward_returns(events: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """Left-join forward returns onto events at event_date."""
    ev = events.rename(columns={"event_date": "date"}).copy()
    ev["date"] = pd.to_datetime(ev["date"])
    merged = ev.merge(fwd, on=["cusip8", "date"], how="inner")
    return merged.rename(columns={"date": "event_date"})


def _rank_ic(signal: np.ndarray, fwd: np.ndarray) -> float:
    if len(signal) < 5:
        return np.nan
    r, _ = stats.spearmanr(signal, fwd)
    return float(r)


def rank_ic_timeseries(events_fwd: pd.DataFrame, signal_col: str) -> pd.DataFrame:
    """Per-date cross-sectional rank IC, per horizon."""
    rows = []
    for h_name, grp_h in events_fwd.groupby("h_name"):
        for ev_date, grp in grp_h.groupby("event_date"):
            rows.append(
                {
                    "event_date": ev_date,
                    "h_name": h_name,
                    "n": len(grp),
                    "ic": _rank_ic(grp[signal_col].values, grp["fwd_ret"].values),
                }
            )
    return pd.DataFrame(rows).dropna(subset=["ic"])


def bootstrap_ci(
    x: np.ndarray, iters: int = BOOTSTRAP_ITERS, ci: float = BOOTSTRAP_CI, seed: int = SEED
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    idx = rng.integers(0, n, size=(iters, n))
    means = x[idx].mean(axis=1)
    lo = np.quantile(means, (1 - ci) / 2)
    hi = np.quantile(means, 1 - (1 - ci) / 2)
    return float(x.mean()), float(lo), float(hi)


def ic_summary(
    ic_ts: pd.DataFrame,
    date_from: str | None = None,
    date_to: str | None = None,
) -> pd.DataFrame:
    """Summarise rank-IC timeseries, optionally filtered to a date window.

    Parameters
    ----------
    date_from, date_to : ISO date strings (inclusive) applied to ``event_date``.
    """
    g_all = ic_ts.copy()
    if date_from is not None:
        g_all = g_all[g_all["event_date"] >= pd.Timestamp(date_from)]
    if date_to is not None:
        g_all = g_all[g_all["event_date"] <= pd.Timestamp(date_to)]

    rows = []
    for h_name, g in tqdm(list(g_all.groupby("h_name")), desc="bootstrap IC"):
        mean_ic, lo, hi = bootstrap_ci(g["ic"].values)
        t_stat = mean_ic / (g["ic"].std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else np.nan
        rows.append(
            {
                "horizon": h_name,
                "mean_ic": mean_ic,
                "ic_std": g["ic"].std(ddof=1),
                "t_stat": t_stat,
                "ci_lo": lo,
                "ci_hi": hi,
                "n_dates": len(g),
                "hit_rate": float((g["ic"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("horizon")


def compute_signal_ic(
    events: pd.DataFrame,
    crsp: pd.DataFrame,
    signal_col: str,
    horizons: dict | None = None,
) -> float:
    """Compute mean rank-IC for a single signal column against 1-week
    forward returns. Used for IC-weighted signal combination.

    Parameters
    ----------
    events : DataFrame with [cusip8, event_date, signal_col]
    crsp   : CRSP daily returns DataFrame
    signal_col : name of the signal column to evaluate
    horizons : optional, defaults to {"1W": 5}

    Returns
    -------
    float : mean rank-IC across all event dates
    """
    if horizons is None:
        horizons = {"1W": 5}

    fwd = forward_returns(crsp, horizons=horizons)
    ev_fwd = attach_forward_returns(events, fwd)

    if ev_fwd.empty:
        return 0.0

    ic_ts = rank_ic_timeseries(ev_fwd, signal_col=signal_col)
    if ic_ts.empty:
        return 0.0

    mean_ic = float(ic_ts["ic"].mean())
    return max(mean_ic, 0.0)  # floor at 0 — negative IC signal gets zero weight
