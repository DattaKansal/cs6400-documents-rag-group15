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
DATASETS = {"qasper", "musique"}


def artifact_stem(system: str, split: str, dataset: str = "qasper") -> str:
    """Keep historical QASPER names while namespacing other benchmarks."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    return f"{system}_{split}" if dataset == "qasper" else f"{system}_{dataset}_{split}"


def chunks_path(split: str, dataset: str = "qasper") -> Path:
    if dataset == "qasper":
        return DATA_PROCESSED / f"qasper_{CHUNK_SPLIT[split]}_chunks.jsonl"
    if dataset == "musique" and split in {"tune", "val"}:
        return DATA_PROCESSED / f"musique_{split}_chunks.jsonl"
    raise ValueError(f"unsupported dataset/split: {dataset}/{split}")


def questions_path(split: str, dataset: str = "qasper") -> Path:
    if dataset == "qasper":
        return DATA_PROCESSED / f"qasper_{split}_questions.jsonl"
    if dataset == "musique" and split in {"tune", "val"}:
        return DATA_PROCESSED / f"musique_{split}_questions.jsonl"
    raise ValueError(f"unsupported dataset/split: {dataset}/{split}")
