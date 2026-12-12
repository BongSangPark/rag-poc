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
    source: str   # 파일 이름 (답변의 출처 표시에 사용)
    text: str


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없습니다: {path.name}")


def _csv_to_text(content: str) -> str:
    reader = csv.DictReader(io.StringIO(content))
    lines = []
    for row in reader:
        parts = [f"{k}: {v.strip()}" for k, v in row.items() if k and v and v.strip()]
        if parts:
            lines.append(" / ".join(parts))
    return "\n".join(lines)


def load_documents(raw_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() == ".csv":
            text = _csv_to_text(_read_text(path))
        elif path.suffix.lower() == ".txt":
            text = _read_text(path)
        else:
            continue
        if text.strip():
            docs.append(Document(source=path.name, text=text))
    return docs
