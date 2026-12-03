"""Repo-relative paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLE = ROOT / "data" / "sample"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
INDEXES = ROOT / "indexes"
CACHE = ROOT / "cache"

# tune = 300-question train sample; it uses train's chunks.
CHUNK_SPLIT = {"train": "train", "tune": "train", "val": "val", "test": "test"}


def chunks_path(split: str) -> Path:
    return DATA_PROCESSED / f"qasper_{CHUNK_SPLIT[split]}_chunks.jsonl"


def questions_path(split: str) -> Path:
    return DATA_PROCESSED / f"qasper_{split}_questions.jsonl"
