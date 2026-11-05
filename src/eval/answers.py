"""Official QASPER answer-F1 contract, adapted from AllenAI's evaluator."""
from __future__ import annotations

import re
import string
from collections import Counter


def answer_text(answer: dict) -> tuple[str, str]:
    if answer["unanswerable"]:
        return "Unanswerable", "none"
    if answer["extractive_spans"]:
        return ", ".join(answer["extractive_spans"]), "extractive"
    if answer["free_form_answer"]:
        return answer["free_form_answer"], "abstractive"
    if answer["yes_no"] is True:
        return "Yes", "boolean"
    if answer["yes_no"] is False:
        return "No", "boolean"
    raise ValueError("annotation does not contain an answer")


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(character for character in text if character not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1_score(prediction: str, ground_truth: str) -> float:
    predicted, gold = normalize_answer(prediction).split(), normalize_answer(ground_truth).split()
    common = Counter(predicted) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(predicted), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def references_from_raw(raw: dict, question_ids: set[str] | None = None) -> dict[str, list[dict]]:
    references = {}
    for paper in raw.values():
        for qa in paper["qas"]:
            qid = qa["question_id"]
            if question_ids is not None and qid not in question_ids:
                continue
            references[qid] = [dict(zip(("answer", "type"), answer_text(row["answer"])))
                               for row in qa["answers"]]
    return references


def evaluate_answers(references: dict[str, list[dict]], predictions: dict[str, str]) -> dict:
    by_type = {name: [] for name in ("extractive", "abstractive", "boolean", "none")}
    scores, missing = [], 0
    for qid, answers in references.items():
        if qid not in predictions:
            scores.append(0.0)
            missing += 1
            continue
        choices = [(token_f1_score(predictions[qid], row["answer"]), row["type"]) for row in answers]
        score, kind = max(choices, key=lambda item: item[0])
        scores.append(score)
        by_type[kind].append(score)
    mean = lambda values: sum(values) / len(values) if values else 0.0
    return {"answer_f1": mean(scores), "answer_f1_by_type": {k: mean(v) for k, v in by_type.items()},
            "n": len(references), "missing_predictions": missing}
