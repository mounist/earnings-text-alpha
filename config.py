"""Central configuration for EarningsTextAlpha."""
from __future__ import annotations

from pathlib import Path

# ---------- Reproducibility ----------
SEED = 42

# ---------- WRDS ----------
WRDS_USERNAME = "mounist"

# ---------- Date ranges ----------
START_DATE = "2010-01-01"
END_DATE = "2024-12-31"
CRSP_START = "2009-01-01"  # buffer for lookback windows

# ---------- FinBERT ----------
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_MAX_TOKENS = 512
FINBERT_BATCH_SIZE = 64

# ---------- Signal / PEAD ----------
SUE_WINSOR_LIMITS = (0.01, 0.01)
IC_HORIZONS_DAYS = {"1W": 5, "2W": 10, "1M": 21, "3M": 63}
BOOTSTRAP_ITERS = 10_000
BOOTSTRAP_CI = 0.95

# ---------- GBM / Monte Carlo ----------
GBM_N_PATHS = 10_000
GBM_HORIZON_DAYS = 63
GBM_DT = 1.0 / 252.0

# ---------- Portfolio ----------
N_QUINTILES = 5
REBALANCE_FREQ = "M"      # monthly
HOLDING_PERIOD_DAYS = 21
MAX_POSITIONS_PER_LEG = 30  # max stocks per long or short leg
# Monthly rebalance portfolio
REBALANCE_N_PER_LEG = 50       # long top 50, short bottom 50
SUE_STALENESS_DAYS  = 90       # SUE older than 90 days is set to NaN
MONTHLY_TC_BPS      = 10.0     # one-way TC in bps (same as before)

TRAIN_END = "2017-12-31"
TEST_START = "2018-01-01"

# ---------- I/O ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "artifacts" / "data"
RESULTS_DIR = ROOT / "artifacts" / "results"
FIG_DIR = ROOT / "artifacts" / "figures"

for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
