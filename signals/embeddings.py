"""FinBERT [CLS] embeddings + linear-algebra analysis (PCA, cosine similarity).

The [CLS] representation of BERT models is the first column of the last hidden
state. For each earnings call we embed the concatenated prepared remarks
(truncated to 512 tokens) and analyse the resulting matrix E ∈ R^{N x 768}:

    * PCA: eigendecomposition of E^T E / (N-1), report explained variance.
    * Cosine similarity: <e_i, e_j> / (||e_i|| ||e_j||) between events.

On W_Q/W_K/W_V: each transformer block projects X into Q, K, V subspaces
(Q = X W_Q, K = X W_K, V = X W_V). Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V
is a learned similarity kernel; W_Q, W_K, W_V are the learned linear maps that
rotate the token embeddings into a subspace where similarity is meaningful for
the downstream task.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from config import FINBERT_BATCH_SIZE, FINBERT_MAX_TOKENS, FINBERT_MODEL, SEED


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FinBertEmbedder:
    def __init__(self, model_name: str = FINBERT_MODEL):
        torch.manual_seed(SEED)
        self.device = _device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, use_safetensors=True).to(self.device).eval()

    @torch.no_grad()
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(
            texts,
            truncation=True,
            max_length=FINBERT_MAX_TOKENS,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        out = self.model(**enc)
        # last_hidden_state: (B, T, 768); [CLS] is index 0
        cls = out.last_hidden_state[:, 0, :].cpu().numpy()
        return cls

    def embed(self, texts: list[str], batch_size: int = FINBERT_BATCH_SIZE) -> np.ndarray:
        N = len(texts)
        E = np.empty((N, 768), dtype=np.float32)
        for i in tqdm(range(0, N, batch_size), desc="embed"):
            E[i : i + batch_size] = self.embed_batch(texts[i : i + batch_size])
        return E


def pca_analysis(E: np.ndarray, n_components: int = 50) -> dict:
    """Centre, fit PCA, return eigenvalues / explained variance."""
    n_components = min(n_components, E.shape[0], E.shape[1])
    pca = PCA(n_components=n_components, random_state=SEED)
    Z = pca.fit_transform(E - E.mean(axis=0, keepdims=True))
    return {
        "scores": Z,
        "eigenvalues": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_evr": np.cumsum(pca.explained_variance_ratio_),
        "components": pca.components_,
    }


def cosine_similarity_matrix(E: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    En = E / norms
    return En @ En.T


def event_concatenated_text(transcripts: pd.DataFrame, max_chars: int = 8000) -> pd.DataFrame:
    """Concatenate components per event, truncating to ``max_chars`` chars."""
    df = transcripts.dropna(subset=["componenttext", "event_date"]).copy()
    df["componenttext"] = df["componenttext"].astype(str)
    grp = (
        df.sort_values(["companyid", "event_date", "componentorder"])
        .groupby(["companyid", "event_date"], dropna=False)["componenttext"]
        .apply(lambda s: " ".join(s)[:max_chars])
        .reset_index()
        .rename(columns={"componenttext": "text"})
    )
    grp["event_date"] = pd.to_datetime(grp["event_date"])
    return grp
