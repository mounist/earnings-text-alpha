"""Matplotlib plots for EarningsTextAlpha diagnostics."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})


def _save(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pca_scree(evr: np.ndarray, name: str = "pca_scree.png") -> Path:
    cum = np.cumsum(evr)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(range(1, len(evr) + 1), evr)
    ax[0].set_title("FinBERT [CLS] PCA — Explained variance")
    ax[0].set_xlabel("Component"); ax[0].set_ylabel("EVR")
    ax[1].plot(range(1, len(cum) + 1), cum, marker="o")
    ax[1].axhline(0.9, ls="--", c="grey"); ax[1].set_ylim(0, 1.02)
    ax[1].set_title("Cumulative EVR"); ax[1].set_xlabel("Component")
    return _save(fig, name)


def plot_ic_bars(ic_summary: pd.DataFrame, name: str = "rank_ic.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(ic_summary))
    ax.bar(x, ic_summary["mean_ic"], yerr=[
        ic_summary["mean_ic"] - ic_summary["ci_lo"],
        ic_summary["ci_hi"] - ic_summary["mean_ic"],
    ], capsize=4)
    ax.set_xticks(x); ax.set_xticklabels(ic_summary.index)
    ax.axhline(0, c="k", lw=0.5)
    ax.set_title("Rank IC (bootstrap 95% CI)"); ax.set_ylabel("Rank IC")
    return _save(fig, name)


def plot_equity_curves(curves: dict[str, pd.Series], name: str = "equity_curves.png") -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, r in curves.items():
        cum = (1 + r.dropna()).cumprod()
        ax.plot(cum.index, cum.values, label=label, lw=1.5)
    ax.set_title("Walk-forward equity curves")
    ax.set_ylabel("Cumulative growth of $1")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, name)


def plot_sentiment_quintile_hist(events: pd.DataFrame, name: str = "sentiment_quintiles.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    for q, g in events.groupby("quintile"):
        ax.hist(g["sentiment"], bins=40, alpha=0.4, label=f"Q{int(q)+1}")
    ax.set_title("FinBERT sentiment by signal quintile")
    ax.set_xlabel("P(pos)-P(neg)"); ax.legend()
    return _save(fig, name)


def plot_gbm_paths(paths: np.ndarray, name: str = "gbm_paths.png", max_show: int = 200) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    show = paths[:max_show]
    ax.plot(show.T, lw=0.3, alpha=0.35, color="steelblue")
    ax.plot(paths.mean(axis=0), lw=2, color="black", label="mean")
    ax.set_title("GBM simulated paths"); ax.set_xlabel("day"); ax.set_ylabel("S_t / S_0")
    ax.legend()
    return _save(fig, name)
