"""WRDS data loader — every SQL query in the project lives here.

All cross-dataset joins use **8-character CUSIP** as the universal key
(IBES uses its own `ticker`; CRSP `dsf` has no ticker column; Compustat
carries 9-char cusip which we truncate to 8).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from config import (
    CRSP_START,
    DATA_DIR,
    END_DATE,
    START_DATE,
    WRDS_USERNAME,
)

try:
    import wrds  # type: ignore
except ImportError:  # pragma: no cover - wrds optional until runtime
    wrds = None


@contextmanager
def _timer(label: str):
    t0 = time.perf_counter()
    yield
    print(f"[wrds_loader] {label}: {time.perf_counter() - t0:,.1f}s")


def connect() -> "wrds.Connection":
    if wrds is None:
        raise RuntimeError("wrds package is not installed; pip install wrds")
    print(f"[wrds_loader] connecting as {WRDS_USERNAME} ...")
    return wrds.Connection(wrds_username=WRDS_USERNAME)


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------
def _cache_path(name: str) -> Path:
    return DATA_DIR / f"{name}.parquet"


def _load_cached(name: str) -> Optional[pd.DataFrame]:
    p = _cache_path(name)
    if p.exists():
        print(f"[wrds_loader] cache hit: {p.name}")
        return pd.read_parquet(p)
    return None


def _save_cache(df: pd.DataFrame, name: str) -> None:
    p = _cache_path(name)
    df.to_parquet(p, index=False)
    print(f"[wrds_loader] cached {len(df):,} rows -> {p.name}")


# ---------------------------------------------------------------------------
# Individual queries
# ---------------------------------------------------------------------------
def fetch_ciq_transcripts(db, refresh: bool = False) -> pd.DataFrame:
    """Capital IQ earnings-call transcripts (prepared remarks only).

    - ``transcriptcomponenttypeid = 1``: prepared remarks / speaker narrative.
    - ``keydeveventtypeid = 48``: Earnings Call (filters out other event types).
    - ``mostimportantdateutc`` is the event date (not the transcript edit time).
    """
    if not refresh:
        c = _load_cached("ciq_transcripts")
        if c is not None:
            return c
    sql = f"""
        SELECT t.transcriptid, t.companyid, t.companyname, t.headline,
               t.keydeveventtypeid,
               t.mostimportantdateutc AS event_ts,
               tc.componenttext, tc.componentorder
        FROM ciq.wrds_transcript_detail t
        JOIN ciq.ciqtranscriptcomponent tc
          ON t.transcriptid = tc.transcriptid
        WHERE t.mostimportantdateutc BETWEEN '{START_DATE}' AND '{END_DATE}'
          AND tc.transcriptcomponenttypeid = 1
          AND t.keydeveventtypeid = 48
        ORDER BY t.mostimportantdateutc, t.companyid, tc.componentorder
    """
    with _timer("ciq_transcripts"):
        df = db.raw_sql(sql, date_cols=["event_ts"])
    df["event_date"] = pd.to_datetime(df["event_ts"]).dt.normalize()
    _save_cache(df, "ciq_transcripts")
    return df


def fetch_transcript_cusip_map(db, refresh: bool = False) -> pd.DataFrame:
    """companyid → gvkey → cusip8 (via ciq.wrds_gvkey + comp.security)."""
    if not refresh:
        c = _load_cached("transcript_cusip_map")
        if c is not None:
            return c
    sql = """
        SELECT g.companyid, g.gvkey, s.tic, LEFT(s.cusip, 8) AS cusip8
        FROM ciq.wrds_gvkey g
        JOIN comp.security s ON g.gvkey = s.gvkey
        WHERE s.cusip IS NOT NULL
          AND g.primaryflag = 1
    """
    with _timer("transcript_cusip_map"):
        df = db.raw_sql(sql)
    # Collapse duplicates (one primary cusip per companyid)
    df = df.sort_values("companyid").drop_duplicates(subset=["companyid"], keep="first")
    _save_cache(df, "transcript_cusip_map")
    return df


def fetch_ibes_actuals(db, refresh: bool = False) -> pd.DataFrame:
    """IBES quarterly EPS actuals. ``pends`` is the fiscal period end date."""
    if not refresh:
        c = _load_cached("ibes_actuals")
        if c is not None:
            return c
    sql = f"""
        SELECT ticker, cusip AS cusip8, oftic, pends, anndats,
               value AS eps_actual, pdicity
        FROM ibes.actu_epsus
        WHERE anndats BETWEEN '{START_DATE}' AND '{END_DATE}'
          AND pdicity = 'QTR'
          AND measure = 'EPS'
          AND usfirm = 1
    """
    with _timer("ibes_actuals"):
        df = db.raw_sql(sql, date_cols=["anndats", "pends"])
    _save_cache(df, "ibes_actuals")
    return df


def fetch_ibes_estimates(db, refresh: bool = False) -> pd.DataFrame:
    """Consensus estimate snapshots (fpi='6' = current quarter)."""
    if not refresh:
        c = _load_cached("ibes_estimates")
        if c is not None:
            return c
    sql = f"""
        SELECT ticker, cusip AS cusip8, fpedats, meanest, stdev, numest,
               statpers, fpi
        FROM ibes.statsum_epsus
        WHERE statpers BETWEEN '{START_DATE}' AND '{END_DATE}'
          AND fpi = '6'
          AND measure = 'EPS'
          AND usfirm = 1
    """
    with _timer("ibes_estimates"):
        df = db.raw_sql(sql, date_cols=["fpedats", "statpers"])
    _save_cache(df, "ibes_estimates")
    return df


def fetch_crsp_daily(db, refresh: bool = False) -> pd.DataFrame:
    """CRSP daily stock file, restricted to US common stocks (shrcd 10,11)
    on NYSE/AMEX/NASDAQ. Adds ticker + cusip8 via crsp.stocknames.
    """
    if not refresh:
        c = _load_cached("crsp_daily")
        if c is not None:
            return c
    sql = f"""
        SELECT d.permno, d.date, d.ret, d.prc, d.vol, d.shrout,
               LEFT(d.cusip, 8) AS cusip8,
               n.ticker, n.shrcd, n.exchcd
        FROM crsp.dsf d
        JOIN crsp.stocknames n
          ON d.permno = n.permno
         AND d.date BETWEEN n.namedt AND n.nameenddt
        WHERE d.date BETWEEN '{CRSP_START}' AND '{END_DATE}'
          AND n.shrcd IN (10, 11)
          AND n.exchcd IN (1, 2, 3)
    """
    with _timer("crsp_daily"):
        df = db.raw_sql(sql, date_cols=["date"])
    _save_cache(df, "crsp_daily")
    return df


def fetch_ff_factors(db, refresh: bool = False) -> pd.DataFrame:
    if not refresh:
        c = _load_cached("ff_factors")
        if c is not None:
            return c
    sql = f"""
        SELECT date, mktrf, smb, hml, umd, rf
        FROM ff.factors_daily
        WHERE date BETWEEN '{START_DATE}' AND '{END_DATE}'
    """
    with _timer("ff_factors"):
        df = db.raw_sql(sql, date_cols=["date"])
    _save_cache(df, "ff_factors")
    return df


def fetch_compustat_sic(db, refresh: bool = False) -> pd.DataFrame:
    """GVKEY → cusip8 + SIC for sector-neutral constraint (annual fundamentals)."""
    if not refresh:
        c = _load_cached("compustat_sic")
        if c is not None:
            return c
    sql = f"""
        SELECT gvkey, tic, LEFT(cusip, 8) AS cusip8,
               sich AS sic, datadate, fyear
        FROM comp.funda
        WHERE datadate BETWEEN '{START_DATE}' AND '{END_DATE}'
          AND indfmt = 'INDL' AND datafmt = 'STD'
          AND popsrc = 'D' AND consol = 'C'
          AND sich IS NOT NULL
          AND cusip IS NOT NULL
    """
    with _timer("compustat_sic"):
        df = db.raw_sql(sql, date_cols=["datadate"])
    _save_cache(df, "compustat_sic")
    return df


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    steps = [
        ("ibes_actuals", fetch_ibes_actuals),
        ("ibes_estimates", fetch_ibes_estimates),
        ("ff_factors", fetch_ff_factors),
        ("compustat_sic", fetch_compustat_sic),
        ("transcript_cusip_map", fetch_transcript_cusip_map),
        ("transcripts", fetch_ciq_transcripts),
        ("crsp_daily", fetch_crsp_daily),
    ]
    # Only connect to WRDS if we actually need to query (refresh or missing cache)
    # Cache filenames differ from dict keys for some loaders
    _cache_names = {
        "transcripts": "ciq_transcripts",
    }
    if not refresh and all(
        _load_cached(_cache_names.get(name, name)) is not None for name, _ in steps
    ):
        out: dict[str, pd.DataFrame] = {}
        for name, _ in tqdm(steps, desc="WRDS loaders (cached)"):
            out[name] = _load_cached(_cache_names.get(name, name))
        return out
    db = connect()
    try:
        out: dict[str, pd.DataFrame] = {}
        for name, fn in tqdm(steps, desc="WRDS loaders"):
            out[name] = fn(db, refresh=refresh)
        return out
    finally:
        db.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    frames = load_all(refresh=args.refresh)
    for k, df in frames.items():
        print(f"{k:22s}  rows={len(df):>12,}  cols={df.shape[1]}")
