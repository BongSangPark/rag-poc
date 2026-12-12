"""2단계 검색: 하이브리드 검색.

- 벡터 검색: 질문 임베딩과 청크 임베딩의 코사인 유사도 순위
- 키워드 검색: 질문의 문자 2-gram(한국어 어절 분리 없이 부분 일치 가능) 중 청크에 포함된 비율 순위
- 두 순위를 RRF(Reciprocal Rank Fusion)로 합쳐 최종 순위를 정합니다.
  점수 스케일이 달라도 순위만 쓰므로 한쪽 점수가 과하게 높아도 치우치지 않습니다.
"""

import re
from dataclasses import dataclass

import numpy as np

from rag_poc import store
from rag_poc.config import DB_PATH, MIN_SCORE, TOP_K
from rag_poc.embedder import embed

RRF_K = 60            # RRF 상수 (표준값)
KEYWORD_MIN = 0.5     # 질문 2-gram의 절반 이상이 청크에 있으면 키워드 근거가 있다고 봄


@dataclass
class Hit:
    source: str
    chunk_index: int
    text: str
    score: float      # 벡터 코사인 유사도 (표시·임계값용)
    keyword: float    # 키워드 일치 비율 (0~1)


def _bigrams(text: str) -> set[str]:
    s = re.sub(r"[\W_]+", "", text.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _ranks(values: np.ndarray) -> np.ndarray:
    """값이 클수록 1등(rank 1)인 순위 배열."""
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def search(query: str, top_k: int = TOP_K) -> list[Hit]:
    with store.connect(DB_PATH) as conn:
        meta, matrix = store.load_all(conn)
    if not meta:
        return []

    # 1) 벡터 점수
    q = embed([query])[0]
    cos = matrix @ q  # 정규화된 벡터이므로 내적 = 코사인 유사도

    # 2) 키워드 점수: 2-gram별 IDF 가중치 (흔한 2-gram일수록 가중치↓)
    chunk_grams = [_bigrams(m["text"]) for m in meta]
    q_grams = _bigrams(query)
    df: dict[str, int] = {}
    for g in q_grams:
        df[g] = sum(1 for cg in chunk_grams if g in cg)
    n = len(meta)
    idf = {g: np.log((n + 1) / (df[g] + 1)) + 1.0 for g in q_grams}
    total = sum(idf.values()) or 1.0
    kw = np.array([
        sum(idf[g] for g in q_grams if g in cg) / total for cg in chunk_grams
    ]) if q_grams else np.zeros(n)

    # 3) RRF 결합
    fused = 1.0 / (RRF_K + _ranks(cos)) + 1.0 / (RRF_K + _ranks(kw))
    order = np.argsort(-fused, kind="stable")[:top_k]

    return [
        Hit(meta[i]["source"], meta[i]["chunk_index"], meta[i]["text"], float(cos[i]), float(kw[i]))
        for i in order
    ]


def passes_threshold(hits: list[Hit]) -> bool:
    """벡터 유사도가 충분하거나, 키워드가 충분히 일치하는 근거가 하나라도 있으면 통과."""
    if not hits:
        return False
    return max(h.score for h in hits) >= MIN_SCORE or max(h.keyword for h in hits) >= KEYWORD_MIN
