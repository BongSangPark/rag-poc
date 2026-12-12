"""3단계 답변: 검색된 청크만 근거로 Claude가 답하도록 프롬프트를 구성합니다."""

import anthropic

from rag_poc.config import CLAUDE_MODEL
from rag_poc.retriever import Hit, passes_threshold, search

SYSTEM_PROMPT = """너는 제공된 [참고 자료]의 내용만 근거로 답하는 도우미다.
- 참고 자료에 없는 내용은 추측하지 말고 "자료에서 확인할 수 없습니다"라고 말한다.
- 답변 문장 끝에 근거가 된 자료 번호를 [1], [2] 형식으로 표시한다.
- 한국어로 답한다."""


def build_user_message(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(
        f"[{i}] (출처: {h.source}, 청크 {h.chunk_index})\n{h.text}"
        for i, h in enumerate(hits, start=1)
    )
    return f"[참고 자료]\n{context}\n\n[질문]\n{question}"


def answer(question: str) -> tuple[str, list[Hit]]:
    hits = search(question)
    if not passes_threshold(hits):
        return "관련 자료를 찾지 못해 답변할 수 없습니다.", hits

    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY는 .env에서 로드됨
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, hits)}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text")
    return text, hits
