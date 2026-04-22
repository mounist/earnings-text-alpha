"""Quintile Q5-Q1 walk-forward backtest.

- Each month-end, rank events observed in the past month by combined signal.
- Long top quintile, short bottom quintile, equal-weight within each leg.
- Hold for HOLDING_PERIOD_DAYS trading days.
- Walk-forward: train 2010-2017, test 2018-2024 (training only used for
  z-score normalisation + de-meaning; the signal construction is unsupervised).
- Benchmark: CRSP value-weighted index (reconstructed from crsp.dsf).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from config import (
    HOLDING_PERIOD_DAYS,
    N_QUINTILES,
    REBALANCE_FREQ,
    TEST_START,
    TRAIN_END,
)


def vw_market_return(crsp: pd.DataFrame) -> pd.Series:
    """Construct CRSP value-weighted index from dsf: mkt_cap-weighted daily ret."""
    df = crsp[["permno", "date", "ret", "prc", "shrout"]].dropna().copy()
    df["date"] = pd.to_datetime(df["date"])
    df["mcap"] = df["prc"].abs() * df["shrout"] * 1000.0  # shrout in thousands
    df["w"] = df.groupby("date")["mcap"].transform(lambda x: x / x.sum())
    mkt = df.groupby("date").apply(lambda g: (g["ret"] * g["w"]).sum())
    mkt.index = pd.to_datetime(mkt.index)
    return mkt.rename("mkt_vw").sort_index()


def combined_signal(sue: pd.DataFrame, sent: pd.DataFrame) -> pd.DataFrame:
    """Z-score SUE and sentiment per event_date, then average.

    Inputs carry cusip8. Returns [cusip8, event_date, sue_z, sent_z, score].
    """
    sue_keep = sue[["cusip8", "event_date", "sue"]].dropna(subset=["cusip8"]).copy()
    sent_keep = sent[["cusip8", "event_date", "sentiment"]].dropna(subset=["cusip8"]).copy()
    sue_keep["event_date"] = pd.to_datetime(sue_keep["event_date"])
    sent_keep["event_date"] = pd.to_datetime(sent_keep["event_date"])

    # nearest date join within 3 days
    sue_keep = sue_keep.sort_values("event_date")
    sent_keep = sent_keep.sort_values("event_date")
    merged = pd.merge_asof(
        sue_keep,
        sent_keep,
        by="cusip8",
        on="event_date",
        direction="backward",
        tolerance=pd.Timedelta("3D"),
    ).dropna(subset=["sue", "sentiment"])

    def _z(x):
        mu, sd = x.mean(), x.std(ddof=1)
        if pd.isna(sd) or sd <= 0:
            return x * 0.0
        return (x - mu) / sd

    merged["sue_z"] = merged.groupby("event_date")["sue"].transform(_z)
    merged["sent_z"] = merged.groupby("event_date")["sentiment"].transform(_z)
    merged["score"] = 0.5 * (merged["sue_z"] + merged["sent_z"])
    return merged


def combined_signal_weighted(
    sue: pd.DataFrame, sent: pd.DataFrame, w_sue: float, w_sent: float
) -> pd.DataFrame:
    """Same as ``combined_signal`` but with arbitrary (w_sue, w_sent) mix.

    Weights are renormalised to sum to 1 so the score stays on a z-score scale.
    """
    base = combined_signal(sue, sent)
    s = float(w_sue) + float(w_sent)
    if s <= 0:
        raise ValueError("weights must sum to > 0")
    a, b = float(w_sue) / s, float(w_sent) / s
    base = base.copy()
    base["score"] = a * base["sue_z"] + b * base["sent_z"]
    return base


def quintile_portfolio_returns(
    events: pd.DataFrame,
    crsp: pd.DataFrame,
    signal_col: str = "score",
    hold_days: int = HOLDING_PERIOD_DAYS,
    tc_bps_one_way: float = 10.0,
) -> pd.DataFrame:
    """Simulate Q5-Q1 event-driven portfolio.

    For every event_date, take the cross-section of events and rank by signal
    into quintiles. Open equal-weighted positions on the next trading day, hold
    for ``hold_days`` days. Overlapping positions are supported; daily portfolio
    return is the average of active-position daily returns.

    NOTE on Sharpe inflation: because we average across many overlapping event
    positions each day (quarterly announcements spread through the calendar ×
    a 21-day hold means hundreds of simultaneous positions), idiosyncratic
    cross-sectional noise is diversified away, which mechanically *reduces the
    daily volatility* of the portfolio series. The annualised Sharpe is thus
    structurally higher than what a single-name or low-concurrency strategy
    would deliver — it should be read as "event-cluster" Sharpe, not as a
    realistic single-trade risk-adjusted return. The per-day ``n_positions``
    column reports how many live positions contributed to that day's return.

    Transaction costs: ``tc_bps_one_way`` bps charged on every position open
    and close (20 bps round-trip per position). Costs are applied per-position
    on the corresponding day, then averaged into the daily portfolio return
    (identical weighting as the gross returns), producing ``ret_net``.
    """
    crsp = crsp[["cusip8", "date", "ret"]].dropna().copy()
    crsp["date"] = pd.to_datetime(crsp["date"])
    crsp = crsp.sort_values(["cusip8", "date"])
    by_tkr = {t: g.set_index("date")["ret"] for t, g in crsp.groupby("cusip8")}

    ev = events.copy()
    ev["event_date"] = pd.to_datetime(ev["event_date"])

    max_n = config.MAX_POSITIONS_PER_LEG

    long_legs = []
    short_legs = []

    for ev_date, grp in ev.groupby("event_date"):
        grp_valid = grp.dropna(subset=[signal_col])
        if len(grp_valid) < 2:
            continue
        ranked = grp_valid.sort_values(signal_col)
        # Bottom N = short leg (quintile=0), Top N = long leg (quintile=4)
        shorts = ranked.head(max_n).copy()
        shorts["quintile"] = 0
        longs = ranked.tail(max_n).copy()
        longs["quintile"] = N_QUINTILES - 1
        short_legs.append(shorts)
        long_legs.append(longs)

    if not long_legs and not short_legs:
        return pd.DataFrame()

    ev = pd.concat(long_legs + short_legs, ignore_index=True)

    # Build daily leg returns by averaging per-position returns
    tc = float(tc_bps_one_way) / 10_000.0
    records = []
    for _, row in ev.iterrows():
        rs = by_tkr.get(row["cusip8"])
        if rs is None:
            continue
        after = rs[rs.index > row["event_date"]].head(hold_days)
        if after.empty:
            continue
        sign = +1.0 if row["quintile"] == N_QUINTILES - 1 else (
            -1.0 if row["quintile"] == 0 else 0.0
        )
        if sign == 0.0:
            continue
        n_days = len(after)
        for i, (d, r) in enumerate(after.items()):
            is_open = i == 0
            is_close = i == n_days - 1
            cost = tc * (int(is_open) + int(is_close))
            records.append((d, sign, float(r), row["quintile"], cost))

    if not records:
        return pd.DataFrame()
    pos = pd.DataFrame(records, columns=["date", "sign", "ret", "quintile", "cost"])
    pos["signed_ret"] = pos["sign"] * pos["ret"]
    pos["signed_ret_net"] = pos["signed_ret"] - pos["cost"]
    # daily portfolio return = average across all live positions
    pr = pos.groupby("date")["signed_ret"].mean().rename("ret").to_frame()
    pr["ret_net"] = pos.groupby("date")["signed_ret_net"].mean()
    pr["tc_drag"] = pos.groupby("date")["cost"].mean()
    pr["n_positions"] = pos.groupby("date").size()
    return pr.sort_index()


def monthly_rebalance_backtest(
    sue: pd.DataFrame,
    sent: pd.DataFrame,
    crsp: pd.DataFrame,
    n_per_leg: int | None = None,
    staleness_days: int | None = None,
    tc_bps_one_way: float | None = None,
) -> pd.DataFrame:
    """Monthly rebalance long-short portfolio.

    At each month-end, take a cross-sectional snapshot of all stocks
    with a valid SUE signal. Rank by combined score (SUE + sentiment
    where available, SUE-only where not). Go long top n_per_leg and
    short bottom n_per_leg. Hold until next month-end, then rebalance.

    Look-ahead bias control:
    - SUE signals are only used after their announcement date (anndats).
    - Sentiment is matched backward only (direction="backward" already
      enforced in combined_signal()).
    - SUE older than staleness_days is set to NaN and excluded.
    - Positions are opened on the FIRST trading day of the new month
      (day after month-end), not on month-end itself, to avoid using
      month-end closing prices.

    Parameters
    ----------
    sue  : output of sue_signal.compute_sue() — [cusip8, event_date, sue, ...]
    sent : output of finbert_signal.score_transcripts() — [cusip8, event_date, sentiment, ...]
    crsp : CRSP daily returns — [cusip8, date, ret]
    n_per_leg : stocks per long/short leg (default: config.REBALANCE_N_PER_LEG)
    staleness_days : max age of SUE signal in days (default: config.SUE_STALENESS_DAYS)
    tc_bps_one_way : one-way TC in bps (default: config.MONTHLY_TC_BPS)

    Returns
    -------
    DataFrame indexed by date with columns:
        ret_gross, ret_net, tc_drag, n_long, n_short
    """
    import config as _cfg

    n_per_leg      = n_per_leg      or _cfg.REBALANCE_N_PER_LEG
    staleness_days = staleness_days or _cfg.SUE_STALENESS_DAYS
    tc_bps         = tc_bps_one_way or _cfg.MONTHLY_TC_BPS
    tc             = tc_bps / 10_000.0

    # ── 1. Build event-level combined signal ────────────────────────────
    combo = combined_signal(sue, sent)
    combo["event_date"] = pd.to_datetime(combo["event_date"])

    # ── 2. Build CRSP daily return lookup ───────────────────────────────
    ret_df = crsp[["cusip8", "date", "ret"]].dropna().copy()
    ret_df["date"] = pd.to_datetime(ret_df["date"])
    ret_df = ret_df.sort_values(["cusip8", "date"])
    by_cusip = {
        c: g.set_index("date")["ret"]
        for c, g in ret_df.groupby("cusip8")
    }

    # Get all trading days
    all_trading_days = ret_df["date"].sort_values().unique()
    all_trading_days = pd.DatetimeIndex(sorted(all_trading_days))

    # ── 3. Generate month-end rebalance dates ────────────────────────────
    date_min = combo["event_date"].min()
    date_max = all_trading_days.max()
    month_ends = pd.date_range(
        start=date_min.to_period("M").to_timestamp("M"),
        end=date_max,
        freq="BME",
    )

    # ── 4. For each month-end, build cross-sectional signal snapshot ─────
    daily_records = []
    prev_longs  = set()
    prev_shorts = set()

    for i, rebal_date in enumerate(month_ends[:-1]):
        next_rebal = month_ends[i + 1]

        cutoff_early = rebal_date - pd.Timedelta(days=staleness_days)
        snap = combo[
            (combo["event_date"] <= rebal_date) &
            (combo["event_date"] >= cutoff_early)
        ].copy()

        if snap.empty:
            continue

        # Keep only the most recent event per cusip8
        snap = (
            snap.sort_values("event_date")
            .groupby("cusip8", as_index=False)
            .last()
        )

        if len(snap) < n_per_leg * 2:
            continue

        # Rank by score, take top/bottom N
        snap_sorted = snap.sort_values("score")
        short_cusips = set(snap_sorted.head(n_per_leg)["cusip8"])
        long_cusips  = set(snap_sorted.tail(n_per_leg)["cusip8"])

        # ── 5. Get trading days for this holding period ──────────────────
        hold_days = all_trading_days[
            (all_trading_days > rebal_date) &
            (all_trading_days <= next_rebal)
        ]

        if len(hold_days) == 0:
            continue

        # ── 6. Compute turnover for TC ───────────────────────────────────
        if prev_longs or prev_shorts:
            long_turn  = len(long_cusips.symmetric_difference(prev_longs)) / max(len(long_cusips | prev_longs), 1)
            short_turn = len(short_cusips.symmetric_difference(prev_shorts)) / max(len(short_cusips | prev_shorts), 1)
            turnover   = 0.5 * (long_turn + short_turn)
        else:
            turnover = 1.0

        tc_drag_period = turnover * 2.0 * tc

        # ── 7. Compute daily portfolio returns ───────────────────────────
        for day_idx, day in enumerate(hold_days):
            long_rets  = [by_cusip[c].get(day, np.nan) for c in long_cusips  if c in by_cusip]
            short_rets = [by_cusip[c].get(day, np.nan) for c in short_cusips if c in by_cusip]

            long_rets  = [r for r in long_rets  if np.isfinite(r)]
            short_rets = [r for r in short_rets if np.isfinite(r)]

            if not long_rets or not short_rets:
                continue

            ret_gross = np.mean(long_rets) - np.mean(short_rets)

            drag = tc_drag_period if day_idx == 0 else 0.0
            ret_net = ret_gross - drag

            daily_records.append({
                "date":      day,
                "ret_gross": ret_gross,
                "ret_net":   ret_net,
                "tc_drag":   drag,
                "n_long":    len(long_rets),
                "n_short":   len(short_rets),
            })

        prev_longs  = long_cusips
        prev_shorts = short_cusips

    if not daily_records:
        return pd.DataFrame()

    result = pd.DataFrame(daily_records).set_index("date").sort_index()
    return result


def split_train_test(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    train = s.loc[:TRAIN_END]
    test = s.loc[TEST_START:]
    return train, test


def performance_stats(daily_ret: pd.Series, rf: pd.Series | None = None) -> dict:
    r = daily_ret.dropna()
    if rf is not None:
        rf = rf.reindex(r.index).fillna(0.0)
        r = r - rf
    if len(r) < 2:
        return {}
    ann_ret = (1 + r).prod() ** (252 / len(r)) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return {
        "n_days": int(len(r)),
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(dd),
        "hit_rate": float((r > 0).mean()),
        "total_return": float(cum.iloc[-1] - 1),
    }
