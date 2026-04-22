"""FinBERT sentiment over real earnings-call prepared remarks.

sentiment_score = P(positive) - P(negative) from ProsusAI/finbert.

Each call has many ``componenttext`` rows (one per speaker paragraph).
We score each component, then average within (companyid, transcriptdate)
using a length weighting so longer sections dominate.
"""
from __future__ import annotations

import time
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import FINBERT_BATCH_SIZE, FINBERT_MAX_TOKENS, FINBERT_MODEL, SEED

# FinBERT label order
_LABELS = ("positive", "negative", "neutral")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FinBertScorer:
    def __init__(self, model_name: str = FINBERT_MODEL):
        torch.manual_seed(SEED)
        self.device = _device()
        print(f"[finbert] loading {model_name} on {self.device}")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_name, use_safetensors=True)
            .to(self.device)
            .eval()
        )
        # FinBERT (ProsusAI) id2label -> {0:'positive',1:'negative',2:'neutral'}
        self.id2label = {i: l.lower() for i, l in self.model.config.id2label.items()}

    @torch.no_grad()
    def score_batch(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(
            texts,
            truncation=True,
            max_length=FINBERT_MAX_TOKENS,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs  # shape (B, 3) in model label order

    def score_texts(self, texts: Iterable[str], batch_size: int = FINBERT_BATCH_SIZE) -> np.ndarray:
        texts = list(texts)
        out = np.empty((len(texts), 3), dtype=np.float32)
        for i in tqdm(range(0, len(texts), batch_size), desc="finbert"):
            batch = texts[i : i + batch_size]
            out[i : i + len(batch)] = self.score_batch(batch)
        return out

    def probs_to_sentiment(self, probs: np.ndarray) -> np.ndarray:
        """Map model probabilities to P(pos) - P(neg) given id2label."""
        pos_idx = next(i for i, l in self.id2label.items() if l == "positive")
        neg_idx = next(i for i, l in self.id2label.items() if l == "negative")
        return probs[:, pos_idx] - probs[:, neg_idx]


def score_transcripts(
    transcripts: pd.DataFrame,
    scorer: FinBertScorer | None = None,
    max_chars: int = 4000,
) -> pd.DataFrame:
    """Compute per-event sentiment from ciq_transcripts rows.

    Concatenates components per (companyid, event_date), truncates to
    ``max_chars`` (the tokenizer then cuts to 512 tokens), and does a single
    forward pass per event. Returns:
    [companyid, event_date, sentiment, n_components, text_chars]
    """
    if scorer is None:
        scorer = FinBertScorer()

    df = transcripts.copy()
    df = df.dropna(subset=["componenttext", "event_date"])
    df["componenttext"] = df["componenttext"].astype(str).str.strip()
    df = df[df["componenttext"].str.len() > 20]

    grp = (
        df.sort_values(["companyid", "event_date", "componentorder"])
        .groupby(["companyid", "event_date"], dropna=False)
        .agg(
            text=("componenttext", lambda s: " ".join(s)[:max_chars]),
            n_components=("componenttext", "count"),
            text_chars=("componenttext", lambda s: int(s.str.len().sum())),
        )
        .reset_index()
    )
    print(f"[finbert] {len(grp):,} events -> scoring ...", flush=True)

    t0 = time.perf_counter()
    probs = scorer.score_texts(grp["text"].tolist())
    grp["sentiment"] = scorer.probs_to_sentiment(probs)
    print(f"[finbert] scored in {time.perf_counter()-t0:,.1f}s", flush=True)
    grp["event_date"] = pd.to_datetime(grp["event_date"])
    return grp[["companyid", "event_date", "sentiment", "n_components", "text_chars"]]
