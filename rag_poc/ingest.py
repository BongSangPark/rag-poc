"""1단계: data/raw 파일 → 청킹 → 임베딩 → SQLite 저장.

실행: .venv\\Scripts\\python -m rag_poc.ingest
"""

from rag_poc.chunker import chunk_text
from rag_poc.config import DB_PATH, RAW_DIR
from rag_poc.embedder import embed
from rag_poc.loader import load_documents
from rag_poc import store


def main() -> None:
    docs = load_documents(RAW_DIR)
    if not docs:
        print(f"[중단] {RAW_DIR} 에 CSV/TXT 파일이 없습니다.")
        return

    with store.connect(DB_PATH) as conn:
        store.reset(conn)  # 매번 깨끗하게 다시 적재
        total = 0
        for doc in docs:
            if doc.rows is not None:
                # CSV: 행 하나를 청크 하나로 (행이 CHUNK_SIZE보다 길 때만 추가로 분할)
                chunks = [c for row in doc.rows for c in chunk_text(row)]
            else:
                chunks = chunk_text(doc.text)
            vectors = embed(chunks)
            store.add_document(conn, doc.source, chunks, vectors)
            total += len(chunks)
            print(f"  - {doc.source}: 청크 {len(chunks)}개")

    print(f"[완료] 문서 {len(docs)}건, 청크 {total}개 → {DB_PATH}")


if __name__ == "__main__":
    main()
