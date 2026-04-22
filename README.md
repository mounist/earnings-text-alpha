# EarningsTextAlpha

Production-grade alpha-research pipeline that combines **FinBERT sentiment** from
real Capital IQ earnings-call transcripts with a **PEAD / SUE** signal built from
real IBES analyst data. All data is sourced from **WRDS** (Capital IQ, IBES, CRSP,
Compustat, Fama-French).

## Pipeline

```
WRDS ─┬─ ciq_transcripts    ─► FinBERT sentiment  ─┐
      ├─ tr_ibes            ─► SUE signal          ├─► combined signal
      ├─ crsp_a_stock       ─► forward returns     │
      ├─ comp_na_daily_all  ─► SIC sector map      │
      └─ ff_all             ─► factor regression ◄─┘
                                    │
                                    ▼
                           IC ▸ GBM ▸ MV Opt ▸ Backtest
```

## Quick start

```bash
pip install -r requirements.txt
python main.py                  # full pipeline
python main.py --stage data     # just pull WRDS
python main.py --stage signals  # compute SUE + FinBERT (requires cached data)
```

The first run will prompt for your WRDS password interactively and cache every
query as Parquet under `artifacts/data/`.

## File layout

```
earnings_text_alpha/
├── config.py                    # central knobs, dates, seed=42
├── data/wrds_loader.py          # every WRDS SQL query lives here
├── signals/
│   ├── sue_signal.py            # (EPS_actual - meanest) / stdev
│   ├── finbert_signal.py        # P(pos) - P(neg) from ProsusAI/finbert
│   └── embeddings.py            # [CLS] embeddings + PCA + cosine sim
├── validation/
│   ├── ic_analysis.py           # rank IC @ 1W/2W/1M/3M + bootstrap CI
│   ├── factor_regression.py     # FF4 regression with Newey-West HAC
│   └── stochastic.py            # GBM MC + first-passage time
├── portfolio/
│   ├── optimization.py          # CVXPY mean-variance, sector-neutral
│   └── backtest.py              # Q5–Q1 walk-forward backtest
├── visualization/plots.py
└── main.py
```

## Signals

**SUE (Signal 1).** Standardized Unexpected Earnings built from IBES:
`SUE_it = (EPS_actual_it − mean_est_it) / std_est_it`, matched to the
announcement date `anndats`. The mean/stdev estimate is the most recent
`statsum_epsus` snapshot strictly **before** `anndats` to eliminate look-ahead.

**FinBERT sentiment (Signal 2).** The prepared-remarks text of each earnings
call (`transcriptcomponenttypeid = 1`) is fed through **ProsusAI/finbert**
truncated to 512 tokens. The event score is `P(positive) − P(negative)`,
averaged across components of the same call.

**Combined signal.** Each raw signal is cross-sectionally z-scored per event
date, then averaged. Portfolios are formed on combined z-score quintiles.

## Linear-algebra notes

- FinBERT's final `[CLS]` embedding lives in ℝ⁷⁶⁸. We stack the per-event
  embeddings into `E ∈ ℝ^{N×768}`, centre, and run PCA on `E`.
- Eigendecomposition of `E^T E / (N−1)` gives the principal components;
  the top-k eigenvalues' cumulative share is the explained-variance curve.
- Cosine similarity `⟨eᵢ, eⱼ⟩ / (‖eᵢ‖‖eⱼ‖)` compares earnings calls.
- Inside each transformer block the projection `W_Q, W_K, W_V ∈ ℝ^{d×d_k}`
  produce `Q = XW_Q, K = XW_K, V = XW_V`, and
  `Attn(Q,K,V) = softmax(QKᵀ/√d_k) V`. The rows of `W` act as learned basis
  vectors that rotate the token representations into a subspace where the
  softmax similarity is maximally informative for the downstream task. The
  `[CLS]` row of the final `V`-projection, after all blocks, is what we read
  off for sentence-level sentiment/embeddings.

## Transfer-learning connection

Both halves of my research portfolio apply the same transfer-learning paradigm:

| Project              | Backbone                 | Downstream                                |
|----------------------|--------------------------|-------------------------------------------|
| Car-damage detection | **ResNet-18** (ImageNet) | fine-tuned on **3,626** damage images     |
| EarningsTextAlpha    | **FinBERT** (financial)  | applied to real Capital IQ transcripts    |

In both cases a large pretrained representation is reused instead of learning
from scratch — feature-extract / fine-tune / linear-probe — because the signal
lives in the geometry of the pretrained embedding space.
