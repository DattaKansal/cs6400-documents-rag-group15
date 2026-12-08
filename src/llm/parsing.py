"""Strict parsers for cached structured LLM outputs."""
from __future__ import annotations

import json
import re


def json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("unterminated JSON code fence")
        text = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        # Some models occasionally surround the requested object with prose or
        # even an earlier draft. Scan for complete objects and use the final
        # one; its exact schema is still validated by the caller.
        decoder = json.JSONDecoder()
        objects = []
        for start, character in enumerate(text):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                objects.append(candidate)
        if not objects:
            raise ValueError("response is not valid JSON") from error
        value = objects[-1]
    if not isinstance(value, dict):
        raise ValueError("response must be a JSON object")
    return value


def parse_gap_review(text: str) -> dict:
    value = json_object(text)
    if set(value) != {"missing", "query", "reason"}:
        raise ValueError("gap response must contain exactly missing, query, and reason")
    missing, query, reason = value["missing"], value["query"], value["reason"]
    if type(missing) is not bool or not isinstance(reason, str) or not reason.strip():
        raise ValueError("missing must be boolean and reason must be a nonempty string")
    if missing:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("a missing gap requires a nonempty query")
        query = query.strip()
    elif query is not None:
        raise ValueError("query must be null when no gap is missing")
    return {"missing": missing, "query": query, "reason": reason.strip()}


def parse_cited_answer(text: str, n_paragraphs: int, *, repair_inline: bool = False) -> dict:
    value = json_object(text)
    if set(value) != {"answer", "citations"}:
        raise ValueError("answer response must contain exactly answer and citations")
    answer, citations = value["answer"], value["citations"]
    if not isinstance(answer, str) or not answer.strip() or not isinstance(citations, list):
        raise ValueError("answer must be nonempty and citations must be an array")
    if (any(type(index) is not int or not 1 <= index <= n_paragraphs for index in citations)
            or len(set(citations)) != len(citations)):
        raise ValueError("citations must be unique in-range paragraph numbers")
    if answer.strip().rstrip(".").lower() == "unanswerable" and citations:
        raise ValueError("an unanswerable response cannot cite paragraphs")
    if answer.strip() in {"Yes", "No"}:
        # Yes/no answers carry provenance only in the citations array.
        if not citations:
            raise ValueError("yes/no answers must identify supporting citations")
        return {"answer": answer.strip(), "citations": citations}
    inline = {int(index) for index in re.findall(r"\[(\d+)\]", answer)}
    if inline != set(citations):
        if not repair_inline:
            raise ValueError("inline citations must exactly match the citations array")
        # The structured citations array is the machine-readable source of
        # truth. Repair presentation only; never invent or change source IDs.
        answer = re.sub(r"\s*\[\d+\]", "", answer).strip()
        if citations:
            answer = f"{answer} " + "".join(f"[{index}]" for index in citations)
    return {"answer": answer.strip(), "citations": citations}


def recover_cited_answer_text(text: str, n_paragraphs: int) -> dict:
    """Recover a labeled/plain-text answer after structured retries are exhausted."""
    text = text.strip()
    if not text:
        return {"answer": "Unanswerable.", "citations": []}
    citations = []
    for raw_index in re.findall(r"\[(\d+)\]", text):
        index = int(raw_index)
        if 1 <= index <= n_paragraphs and index not in citations:
            citations.append(index)
    answer_matches = list(re.finditer(r"(?im)^\s*answer\s*:\s*", text))
    if answer_matches:
        text = text[answer_matches[-1].end():]
    text = re.sub(r"(?im)^\s*citations?\s*:.*$", "", text).strip()
    if not text:
        return {"answer": "Unanswerable.", "citations": []}
    bare = re.sub(r"\s*\[\d+\]", "", text).strip().rstrip(".!").lower()
    if bare in {"yes", "no"}:
        return {"answer": bare.capitalize(), "citations": citations}
    inline = {int(index) for index in re.findall(r"\[(\d+)\]", text)}
    if inline != set(citations):
        text = re.sub(r"\s*\[\d+\]", "", text).strip()
        if citations:
            text = f"{text} " + "".join(f"[{index}]" for index in citations)
    return {"answer": text, "citations": citations}


def strip_inline_citations(answer: str) -> str:
    """Remove paragraph markers before official answer-F1 scoring."""
    return re.sub(r"\s*\[\d+\]", "", answer).strip()


def answer_for_scoring(answer: str) -> str:
    """Answer text for F1 scoring: unwrap a stored JSON response, then drop citation markers."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip())
    if text.startswith("{"):
        try:
            answer = str(json.loads(text)["answer"])
        except (json.JSONDecodeError, KeyError, TypeError):
            match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            if match:
                answer = json.loads(f'"{match.group(1)}"')
    return strip_inline_citations(answer)
