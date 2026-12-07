"""Embedding model wrapper."""

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Creates normalized sentence-transformer embeddings."""

    def __init__(self, model_name: str) -> None:
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as error:
            raise RuntimeError(
                f"Could not load embedding model '{model_name}'. Check your connection and model name."
            ) from error

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return normalized float32 embeddings suitable for inner-product search."""
        if not texts:
            raise ValueError("Cannot embed an empty list of texts")
        return self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
