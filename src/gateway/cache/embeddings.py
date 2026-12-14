"""Pluggable text embedding providers for low-latency local semantic caching."""

from __future__ import annotations

import hashlib
import re
from threading import Lock
from typing import Protocol

import numpy as np


class EmbeddingProvider(Protocol):
    dimension: int

    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: list[str]) -> np.ndarray: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class FastEmbedProvider:
    """Local CPU ONNX embedding provider (BAAI/bge-small-en-v1.5, 384-dim).

    Lazily loads the ONNX model on first call so startup remains instant.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self.dimension = 384
        self._model = None
        self._lock = Lock()

    def _ensure_loaded(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(model_name=self.model_name)
                    probe = next(iter(self._model.embed(["probe"])))
                    self.dimension = int(len(probe))
        return self._model

    def embed(self, text: str) -> np.ndarray:
        model = self._ensure_loaded()
        vec = next(iter(model.embed([text])))
        return _l2_normalize(np.asarray(vec, dtype=np.float32))

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._ensure_loaded()
        vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in model.embed(texts)])
        return _l2_normalize(vecs)


class DeterministicHashEmbedder:
    """Zero-download deterministic bag-of-tokens + char-trigram embedder for offline unit tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _featurize(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
        tokens = cleaned.split()
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i : i + 3]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return _l2_normalize(vec)

    def embed(self, text: str) -> np.ndarray:
        return self._featurize(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._featurize(t) for t in texts])
