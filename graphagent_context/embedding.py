import hashlib
import numpy as np
from typing import List


class BGEM3Embedder:
    """Dense encoder f_emb of Eq. (3)/(5). Needs `sentence-transformers`."""

    def __init__(self, model_name="BAAI/bge-m3", device=None, batch_size=32):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        e = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=False)
        return np.asarray(e, dtype=np.float32)


class HashEmbedder:
    """Dependency-free bag-of-hashed-words embedder, for tests and smoke runs only."""

    def __init__(self, dim=256):
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        from .utils import tokenize
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out
