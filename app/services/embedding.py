import hashlib
import math
from typing import List

import numpy as np


class EmbeddingService:
    """Generates vector embeddings for log messages.
    
    Uses a lightweight TF-IDF-inspired approach locally.
    In production, swap in OpenAI embeddings or a local model.
    """

    def __init__(self, dimension: int = 128):
        self.dimension = dimension
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._doc_count = 0

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = []
        current = []
        for ch in text:
            if ch.isalnum():
                current.append(ch)
            else:
                if current:
                    tokens.append("".join(current))
                    current = []
        if current:
            tokens.append("".join(current))
        return tokens

    def _hash_token(self, token: str) -> int:
        h = hashlib.md5(token.encode()).hexdigest()
        return int(h, 16) % self.dimension

    def embed(self, text: str) -> np.ndarray:
        """Generate a fixed-dimension embedding for a log message."""
        tokens = self._tokenize(text)
        vector = np.zeros(self.dimension, dtype=np.float64)

        if not tokens:
            return vector

        # Build a sparse hash-based TF vector
        tf: dict[int, float] = {}
        for token in tokens:
            idx = self._hash_token(token)
            tf[idx] = tf.get(idx, 0) + 1.0

        # Normalize TF
        max_tf = max(tf.values()) if tf else 1.0
        for idx, count in tf.items():
            vector[idx] = 0.5 + 0.5 * (count / max_tf)

        # L2 normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple log messages."""
        embeddings = np.zeros((len(texts), self.dimension), dtype=np.float64)
        for i, text in enumerate(texts):
            embeddings[i] = self.embed(text)
        return embeddings

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))
