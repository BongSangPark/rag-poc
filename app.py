"""Streamlit 프론트엔드: 질문 입력 → 관련 청크 검색 → Claude 답변 + 근거 청크 표시.

실행: .venv\\Scripts\\python -m streamlit run app.py
사전 준비: .venv\\Scripts\\python -m rag_poc.ingest  (벡터 DB 생성)
"""

import os

import streamlit as st

from rag_poc.answer import answer
from rag_poc.config import CLAUDE_MODEL, DB_PATH, MIN_SCORE, TOP_K  # .env 로드 포함
from rag_poc.store import connect, load_all

st.set_page_config(page_title="RAG PoC", page_icon="📚", layout="wide")

# 접속 비밀번호 (APP_PASSWORD가 설정된 경우에만 적용). 공개 서버에서 API 비용 남용 방지용.
APP_PASSWORD = os.getenv("APP_PASSWORD")
if APP_PASSWORD and not st.session_state.get("authed"):
    pw = st.text_input("접속 비밀번호", type="password")
    if pw and pw == APP_PASSWORD:
        st.session_state["authed"] = True
        st.rerun()
    elif pw:
        st.error("비밀번호가 올바르지 않습니다.")
    st.stop()
st.title("📚 공공데이터 RAG PoC")
st.caption(f"벡터 DB: SQLite · 답변 모델: {CLAUDE_MODEL} · 검색 상위 {TOP_K}개 · 최소 유사도 {MIN_SCORE}")

# 사이드바: 벡터 DB 상태
with st.sidebar:
    st.header("벡터 DB 상태")
    if DB_PATH.exists():
        with connect(DB_PATH) as conn:
            meta, _ = load_all(conn)
        sources = sorted({m["source"] for m in meta})
        st.metric("청크 수", len(meta))
        st.metric("문서 수", len(sources))
        with st.expander("적재된 문서 목록"):
            for s in sources:
                st.write(f"- {s}")
    else:
        st.warning("벡터 DB가 없습니다. 먼저 `python -m rag_poc.ingest`를 실행하세요.")

question = st.text_input("질문을 입력하세요", placeholder="예: 이 데이터의 주요 내용은 무엇인가요?")

if st.button("질문하기", type="primary", disabled=not question.strip() or not DB_PATH.exists()):
    with st.spinner("관련 청크를 찾고 답변을 생성하는 중..."):
        try:
            text, hits = answer(question.strip())
        except Exception as e:  # API 키 누락, 네트워크 오류 등
            st.error(f"답변 생성 중 오류: {e}")
            st.stop()

    st.subheader("답변")
    st.write(text)

    st.subheader("근거 청크")
    if not hits:
        st.info("검색 결과가 없습니다.")
    for i, h in enumerate(hits, start=1):
        with st.expander(f"[{i}] {h.source} · 청크 {h.chunk_index} · 유사도 {h.score:.3f} · 키워드 {h.keyword:.2f}"):
            st.write(h.text)
