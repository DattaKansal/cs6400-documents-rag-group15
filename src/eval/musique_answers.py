"""MuSiQue official-style exact match and token F1, including aliases."""
from __future__ import annotations

from collections import Counter

from src.eval.answers import normalize_answer


def answer_scores(prediction: str, references: list[str]) -> tuple[float, float]:
    predicted = normalize_answer(prediction)
    pred_tokens = predicted.split()
    best_em = best_f1 = 0.0
    for reference in references:
        gold = normalize_answer(reference)
        gold_tokens = gold.split()
        em = float(predicted == gold)
        if not gold_tokens or not pred_tokens:
            f1 = float(gold_tokens == pred_tokens)
        else:
            overlap = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
            if not overlap:
                f1 = 0.0
            else:
                precision, recall = overlap / len(pred_tokens), overlap / len(gold_tokens)
                f1 = 2 * precision * recall / (precision + recall)
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return best_em, best_f1


def evaluate_musique_answers(questions: list[dict], predictions: dict[str, str]) -> dict:
    rows = []
    missing = 0
    for question in questions:
        prediction = predictions.get(question["question_id"])
        if prediction is None:
            missing += 1
            em = f1 = 0.0
        else:
            references = [question["answer"], *question.get("answer_aliases", [])]
            em, f1 = answer_scores(prediction, references)
        rows.append((question["hop_count"], em, f1))

    def summarize(selected):
        return {"n": len(selected),
                "answer_em": sum(row[1] for row in selected) / len(selected) if selected else 0.0,
                "answer_f1": sum(row[2] for row in selected) / len(selected) if selected else 0.0}

    hops = sorted({row[0] for row in rows})
    return {**summarize(rows), "missing_predictions": missing,
            "by_hop": {str(hop): summarize([row for row in rows if row[0] == hop]) for hop in hops}}
