"""Prompt templates. Changing any text here changes cache keys, so earlier responses won't be reused."""

ANSWER_SYSTEM = (
    "Answer using only the numbered paragraphs provided. Give the shortest direct answer supported "
    "by the text; do not explain, restate the question, or add background. For a boolean question, "
    "the answer value must be exactly Yes or No, with no punctuation or explanation. For every other "
    "answerable question, cite supporting paragraphs inline as [1], [2], etc. If the paragraphs do "
    "not contain the answer, use the answer Unanswerable. Return strict JSON with exactly two keys: "
    "answer (a string) and citations (the unique one-based paragraph numbers used). For boolean "
    "answers, keep the answer exactly Yes or No and put provenance only in citations. Return no markdown."
)

DECOMPOSE_SYSTEM = (
    "Split the question into the 1-4 distinct pieces of information needed to answer it. "
    "Return one piece per line, with no numbering or extra text."
)

ASPECT_SELECTION_SYSTEM = (
    "You select a complementary set of evidence paragraphs from a scientific paper. "
    "Identify the distinct information needs in the question, then choose up to the requested number "
    "of numbered paragraphs that jointly cover those needs. Use only the supplied paragraphs. "
    "Return strict JSON with exactly two keys: aspects (an array of short strings) and selected "
    "(an array of unique one-based paragraph numbers). Return no markdown or extra text."
)

GAP_REVIEW_SYSTEM = (
    "You review evidence selected for a question about a scientific paper. Decide whether a distinct "
    "piece of information needed to answer the question is missing. If so, write one short, targeted "
    "search query for that missing information. Return strict JSON with exactly three keys: missing "
    "(boolean), query (a string when missing is true, otherwise null), and reason (a short string). "
    "Do not answer the question and return no markdown or extra text."
)


def answer_prompt(question: str, paragraphs: list[str], answer_type: str | None = None) -> str:
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs, 1))
    kind = f"\nExpected answer type: {answer_type}." if answer_type else ""
    return f"Paragraphs:\n\n{context}\n\nQuestion: {question}{kind}"


def decompose_prompt(question: str) -> str:
    return f"Question: {question}"


def aspect_selection_prompt(question: str, paragraphs: list[str], k: int) -> str:
    context = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(paragraphs, 1))
    return (f"Question: {question}\n\nCandidate paragraphs:\n\n{context}\n\n"
            f"Select at most {k} paragraphs. Every selected number must be between 1 and "
            f"{len(paragraphs)}.")


def gap_review_prompt(question: str, paragraphs: list[str]) -> str:
    context = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(paragraphs, 1))
    return f"Question: {question}\n\nSelected evidence:\n\n{context}"
