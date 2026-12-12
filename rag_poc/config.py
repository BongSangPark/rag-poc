"""프로젝트 공통 설정. 값은 여기서만 바꾸면 됩니다."""

from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # ANTHROPIC_API_KEY 등을 .env에서 읽음

RAW_DIR = ROOT / "data" / "raw"          # 공공데이터 원본 파일(CSV/TXT) 위치
DB_PATH = ROOT / "data" / "rag.db"       # SQLite 벡터 DB

# 임베딩: 로컬 다국어 모델 (API 키 불필요)
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# 청킹
CHUNK_SIZE = 500      # 청크 최대 글자 수
CHUNK_OVERLAP = 80    # 인접 청크 겹치는 글자 수

# 검색
TOP_K = 4             # 질문과 가장 유사한 청크 개수
MIN_SCORE = 0.30      # 이 값 미만이면 근거 부족으로 보고 LLM을 호출하지 않음

# 답변 (Claude)
CLAUDE_MODEL = "claude-haiku-5-5"
