"""Prompt templates. Changing any text here changes cache keys, so earlier responses won't be reused."""

ANSWER_SYSTEM = (
    "You answer questions about a scientific paper using only the numbered paragraphs provided. "
    "Cite the paragraphs you use as [1], [2], etc. If the paragraphs do not contain the answer, "
    "reply exactly: Unanswerable."
)

DECOMPOSE_SYSTEM = (
    "Split the question into the 1-4 distinct pieces of information needed to answer it. "
    "Return one piece per line, with no numbering or extra text."
)


def answer_prompt(question: str, paragraphs: list[str]) -> str:
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs, 1))
    return f"Paragraphs:\n\n{context}\n\nQuestion: {question}"


def decompose_prompt(question: str) -> str:
    return f"Question: {question}"
