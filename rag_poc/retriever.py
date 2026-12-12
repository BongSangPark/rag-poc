"""2단계 검색: 질문을 임베딩하고 SQLite의 청크 중 코사인 유사도가 높은 K개를 고릅니다."""

from dataclasses import dataclass

from rag_poc import store
from rag_poc.config import DB_PATH, MIN_SCORE, TOP_K
from rag_poc.embedder import embed


@dataclass
class Hit:
    source: str
    chunk_index: int
    text: str
    score: float


def search(query: str, top_k: int = TOP_K) -> list[Hit]:
    with store.connect(DB_PATH) as conn:
        meta, matrix = store.load_all(conn)
    if not meta:
        return []

    q = embed([query])[0]
    scores = matrix @ q  # 정규화된 벡터이므로 내적 = 코사인 유사도
    order = scores.argsort()[::-1][:top_k]
    return [
        Hit(meta[i]["source"], meta[i]["chunk_index"], meta[i]["text"], float(scores[i]))
        for i in order
    ]


def passes_threshold(hits: list[Hit]) -> bool:
    return bool(hits) and hits[0].score >= MIN_SCORE
