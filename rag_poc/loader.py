"""data/raw 폴더의 CSV/TXT 파일을 읽어 문서 텍스트로 바꿉니다.

- CSV: 행마다 "컬럼명: 값" 형태로 풀어 씁니다. (공공데이터 CSV는 보통 UTF-8 또는 CP949)
- TXT: 그대로 읽습니다.
"""

import csv
import io
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    source: str                 # 파일 이름 (답변의 출처 표시에 사용)
    text: str                   # 전체 텍스트 (TXT용)
    rows: list[str] | None = None  # CSV는 행 하나하나를 담음 → 행 단위 청킹에 사용


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없습니다: {path.name}")


def _csv_to_rows(content: str) -> list[str]:
    """CSV 한 행 = 문자열 한 개. 빈 값은 제외하고 '컬럼: 값' 형태로 이어 붙입니다."""
    reader = csv.DictReader(io.StringIO(content))
    rows = []
    for row in reader:
        parts = [f"{k.strip()}: {v.strip()}" for k, v in row.items() if k and v and v.strip()]
        if parts:
            rows.append(" / ".join(parts))
    return rows


def load_documents(raw_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() == ".csv":
            rows = _csv_to_rows(_read_text(path))
            if rows:
                docs.append(Document(source=path.name, text="\n".join(rows), rows=rows))
        elif path.suffix.lower() == ".txt":
            text = _read_text(path)
            if text.strip():
                docs.append(Document(source=path.name, text=text))
    return docs
