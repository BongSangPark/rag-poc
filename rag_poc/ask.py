"""질의응답 CLI.

실행: .venv\\Scripts\\python -m rag_poc.ask "질문 내용"
      .venv\\Scripts\\python -m rag_poc.ask        (대화형, 빈 줄 입력 시 종료)
"""

import sys

from rag_poc.answer import answer


def ask_once(question: str) -> None:
    text, hits = answer(question)
    print(f"\n[답변]\n{text}\n")
    print("[참고 청크]")
    for i, h in enumerate(hits, start=1):
        print(f"  [{i}] {h.source} (청크 {h.chunk_index}, 유사도 {h.score:.3f}, 키워드 {h.keyword:.2f})")
        print(f"      {h.text[:120].replace(chr(10), ' ')}...")


def main() -> None:
    if len(sys.argv) > 1:
        ask_once(" ".join(sys.argv[1:]))
        return
    while True:
        q = input("\n질문> ").strip()
        if not q:
            break
        ask_once(q)


if __name__ == "__main__":
    main()
