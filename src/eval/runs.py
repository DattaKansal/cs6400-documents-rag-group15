"""Run files: {"question_id", "ranked": [chunk_id] best first, "scores": [float]} per line."""
from pathlib import Path

from src.io_utils import read_jsonl, write_jsonl


def save_run(path: str | Path, rows: list[dict]) -> int:
    for r in rows:
        if not {"question_id", "ranked", "scores"} <= r.keys():
            raise ValueError(f"run row missing fields: {sorted(r.keys())}")
        if len(r["ranked"]) != len(r["scores"]):
            raise ValueError(f"{r['question_id']}: ranked/scores length mismatch")
        if len(set(r["ranked"])) != len(r["ranked"]):
            raise ValueError(f"{r['question_id']}: duplicate chunk ids in ranking")
    return write_jsonl(path, rows)


def load_run(path: str | Path) -> dict[str, list[str]]:
    """question_id -> ranked chunk ids."""
    return {r["question_id"]: r["ranked"] for r in read_jsonl(path)}
