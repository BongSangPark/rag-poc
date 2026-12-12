"""텍스트를 청크로 나눕니다. 문단 단위로 묶고, 너무 긴 문단은 글자 수 기준으로 자릅니다."""

from rag_poc.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

    # 1) 긴 문단은 size 단위로 자르기 (앞뒤 overlap만큼 겹치게)
    pieces: list[str] = []
    for p in paragraphs:
        if len(p) <= size:
            pieces.append(p)
            continue
        start = 0
        while start < len(p):
            pieces.append(p[start:start + size])
            if start + size >= len(p):
                break
            start += size - overlap

    # 2) 짧은 조각은 size 안에서 이어 붙이기
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= size:
            current = f"{current}\n{piece}"
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks
