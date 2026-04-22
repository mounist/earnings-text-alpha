"""Geometric Brownian Motion Monte-Carlo with first-passage time analysis.

dS_t = mu S_t dt + sigma S_t dW_t
S_{t+dt} = S_t * exp( (mu - 0.5 sigma^2) dt + sigma sqrt(dt) Z )

We estimate (mu, sigma) separately for each sentiment quintile by pooling
CRSP daily returns for events in that quintile over the H-day window, then
simulate GBM_N_PATHS x GBM_HORIZON_DAYS paths per quintile and record the
first-passage time to an ``up_barrier`` / ``down_barrier`` expressed in
standard deviations of log-returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import GBM_DT, GBM_HORIZON_DAYS, GBM_N_PATHS, SEED


def estimate_gbm_params(returns: np.ndarray, dt: float = GBM_DT) -> tuple[float, float]:
    """Given daily simple returns, return (mu, sigma) as annualized drift / vol."""
    r = np.asarray(returns)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return (np.nan, np.nan)
    lr = np.log1p(r)
    mu = lr.mean() / dt + 0.5 * (lr.std(ddof=1) ** 2) / dt
    sigma = lr.std(ddof=1) / np.sqrt(dt)
    return float(mu), float(sigma)


def simulate_gbm(
    mu: float,
    sigma: float,
    n_paths: int = GBM_N_PATHS,
    horizon: int = GBM_HORIZON_DAYS,
    dt: float = GBM_DT,
    S0: float = 1.0,
    seed: int = SEED,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_paths, horizon))
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    logS = np.cumsum(drift + diffusion, axis=1) + np.log(S0)
    return np.exp(logS)


def first_passage_time(paths: np.ndarray, up: float, down: float) -> dict:
    """Return stats on time-to-barrier (in days). ``up``, ``down`` are price levels.

    - ``hit_up_frac``: fraction of paths that hit ``up`` before ``down``.
    - ``mean_fpt_up``: mean first-passage time (days) among paths that hit ``up``.
    """
    hit_up = paths >= up
    hit_dn = paths <= down
    first_up = np.where(hit_up.any(axis=1), hit_up.argmax(axis=1), paths.shape[1])
    first_dn = np.where(hit_dn.any(axis=1), hit_dn.argmax(axis=1), paths.shape[1])
    up_first = first_up < first_dn
    dn_first = first_dn < first_up
    return {
        "hit_up_frac": float(up_first.mean()),
        "hit_dn_frac": float(dn_first.mean()),
        "no_hit_frac": float((~(up_first | dn_first)).mean()),
        "mean_fpt_up": float(first_up[up_first].mean()) if up_first.any() else np.nan,
        "mean_fpt_dn": float(first_dn[dn_first].mean()) if dn_first.any() else np.nan,
    }


def run_by_quintile(
    events_fwd: pd.DataFrame, signal_col: str, crsp: pd.DataFrame
) -> pd.DataFrame:
    """Estimate GBM params + run MC per signal quintile.

    events_fwd must contain [cusip8, event_date, <signal_col>] and will be joined
    to CRSP on (cusip8, date) to sample returns.
    """
    crsp = crsp[["cusip8", "date", "ret"]].dropna().copy()
    crsp["date"] = pd.to_datetime(crsp["date"])
    ev = events_fwd.copy()
    ev["event_date"] = pd.to_datetime(ev["event_date"])

    # Pool post-event returns for H days after each event
    returns_by_q: dict[int, list[float]] = {}
    ev["quintile"] = pd.qcut(ev[signal_col], 5, labels=False, duplicates="drop")
    crsp_by_tkr = {t: g.sort_values("date") for t, g in crsp.groupby("cusip8")}

    for _, row in ev.dropna(subset=["quintile"]).iterrows():
        g = crsp_by_tkr.get(row["cusip8"])
        if g is None:
            continue
        mask = (g["date"] > row["event_date"]) & (
            g["date"] <= row["event_date"] + pd.Timedelta(days=120)
        )
        rr = g.loc[mask, "ret"].head(GBM_HORIZON_DAYS).tolist()
        returns_by_q.setdefault(int(row["quintile"]), []).extend(rr)

    rows = []
    for q, rr in sorted(returns_by_q.items()):
        mu, sigma = estimate_gbm_params(np.array(rr))
        if not np.isfinite(mu):
            continue
        paths = simulate_gbm(mu, sigma, seed=SEED + q)
        up = np.exp(+1.0 * sigma * np.sqrt(GBM_DT * GBM_HORIZON_DAYS))  # 1 sd up
        dn = np.exp(-1.0 * sigma * np.sqrt(GBM_DT * GBM_HORIZON_DAYS))  # 1 sd dn
        fpt = first_passage_time(paths, up=up, down=dn)
        rows.append(
            {
                "quintile": q,
                "n_returns": len(rr),
                "mu_annual": mu,
                "sigma_annual": sigma,
                **fpt,
            }
        )
    return pd.DataFrame(rows).set_index("quintile")
