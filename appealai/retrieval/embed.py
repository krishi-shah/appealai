"""BGE small embeddings through ONNX (fastembed), so the API needs no PyTorch."""

from collections.abc import Sequence

import numpy as np
from fastembed import TextEmbedding

# BGE v1.5 is trained with this instruction on queries only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    dim = 384

    def __init__(self, model_name: str):
        self._model = TextEmbedding(model_name)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.array(list(self._model.embed(list(texts), batch_size=64)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([QUERY_PREFIX + t for t in texts])

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)
