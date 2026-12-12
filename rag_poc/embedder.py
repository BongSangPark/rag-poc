"""로컬 임베딩 모델. 처음 호출 시 모델을 한 번 내려받습니다."""

from functools import lru_cache

import numpy as np

from rag_poc.config import EMBED_MODEL


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    """정규화된 벡터를 반환합니다. 정규화했으므로 내적 = 코사인 유사도입니다."""
    vecs = _model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)
