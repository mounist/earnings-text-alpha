"""SUE (Standardized Unexpected Earnings) signal from real IBES data.

SUE_{i,t} = (EPS_actual_{i,t} - meanest_{i,t}) / stdev_{i,t}

Look-ahead control: for every (cusip8, pends, anndats) in ``actu_epsus`` we
join to the most recent ``statsum_epsus`` snapshot with ``fpedats = pends``
and ``statpers < anndats``. Join key is 8-char CUSIP so IBES and CRSP can be
reconciled downstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import SUE_WINSOR_LIMITS


def _winsorize(s: pd.Series, limits=SUE_WINSOR_LIMITS) -> pd.Series:
    lo = s.quantile(limits[0])
    hi = s.quantile(1 - limits[1])
    return s.clip(lower=lo, upper=hi)


def compute_sue(actuals: pd.DataFrame, estimates: pd.DataFrame) -> pd.DataFrame:
    """Join actuals with the most-recent pre-announcement consensus snapshot.

    Parameters
    ----------
    actuals : DataFrame  [ticker, cusip8, pends, anndats, eps_actual, ...]
    estimates : DataFrame  [ticker, cusip8, fpedats, meanest, stdev, numest, statpers, ...]

    Returns
    -------
    DataFrame  [cusip8, ticker, event_date, eps_actual, meanest, stdev, numest, sue, fpedats]
    """
    est = estimates.copy()
    est["statpers"] = pd.to_datetime(est["statpers"])
    est["fpedats"] = pd.to_datetime(est["fpedats"])
    est = est.dropna(subset=["meanest", "stdev", "cusip8"])
    est = est[est["stdev"] > 0]
    est = est.sort_values(["cusip8", "fpedats", "statpers"])

    act = actuals.copy()
    act["anndats"] = pd.to_datetime(act["anndats"])
    act["pends"] = pd.to_datetime(act["pends"])
    act = act.dropna(subset=["eps_actual", "anndats", "pends", "cusip8"])
    act = act.sort_values(["cusip8", "anndats"])

    merged = act.merge(
        est,
        left_on=["cusip8", "pends"],
        right_on=["cusip8", "fpedats"],
        how="inner",
        suffixes=("_act", "_est"),
    )
    merged = merged[merged["statpers"] < merged["anndats"]]
    if merged.empty:
        return merged
    # Keep the LATEST pre-announcement snapshot per (cusip8, anndats)
    merged = (
        merged.sort_values(["cusip8", "anndats", "statpers"])
        .groupby(["cusip8", "anndats"], as_index=False)
        .tail(1)
    )

    merged["sue"] = (merged["eps_actual"] - merged["meanest"]) / merged["stdev"]
    merged = merged.replace([np.inf, -np.inf], np.nan).dropna(subset=["sue"])
    merged["sue"] = _winsorize(merged["sue"])

    out = merged.rename(columns={"anndats": "event_date", "ticker_act": "ticker"})[
        ["cusip8", "ticker", "event_date", "eps_actual", "meanest", "stdev", "numest", "sue", "fpedats"]
    ]
    return out.reset_index(drop=True)


def summary(sue_df: pd.DataFrame) -> pd.Series:
    return sue_df["sue"].describe()
