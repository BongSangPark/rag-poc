"""SQLite 벡터 저장소. 청크 텍스트와 임베딩 벡터(float32 BLOB)를 한 DB에 저장합니다."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from rag_poc.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   BLOB NOT NULL,
    dim         INTEGER NOT NULL
);
"""


@contextmanager
def connect(db_path: Path = DB_PATH):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def reset(conn: sqlite3.Connection) -> None:
    conn.executescript("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS documents;")
    conn.executescript(SCHEMA)


def add_document(conn: sqlite3.Connection, source: str, chunks: list[str], vectors: np.ndarray) -> None:
    cur = conn.execute("INSERT INTO documents (source) VALUES (?)", (source,))
    doc_id = cur.lastrowid
    rows = [
        (doc_id, i, text, vec.astype(np.float32).tobytes(), vec.shape[0])
        for i, (text, vec) in enumerate(zip(chunks, vectors))
    ]
    conn.executemany(
        "INSERT INTO chunks (document_id, chunk_index, text, embedding, dim) VALUES (?, ?, ?, ?, ?)",
        rows,
    )


def load_all(conn: sqlite3.Connection) -> tuple[list[dict], np.ndarray]:
    """모든 청크를 메타데이터 리스트와 (N, dim) 행렬로 반환합니다."""
    rows = conn.execute(
        """SELECT c.id, d.source, c.chunk_index, c.text, c.embedding, c.dim
           FROM chunks c JOIN documents d ON d.id = c.document_id
           ORDER BY c.id"""
    ).fetchall()
    if not rows:
        return [], np.empty((0, 0), dtype=np.float32)
    meta = [{"id": r[0], "source": r[1], "chunk_index": r[2], "text": r[3]} for r in rows]
    matrix = np.vstack([np.frombuffer(r[4], dtype=np.float32, count=r[5]) for r in rows])
    return meta, matrix
