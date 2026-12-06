"""Build deterministic MuSiQue tune/validation pooled-corpus artifacts."""
from __future__ import annotations

import json

from src.data.musique import build_split
from src.io_utils import write_jsonl
from src.paths import RESULTS, chunks_path, questions_path


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split in ("tune", "val"):
        chunks, questions, stats = build_split(split)
        write_jsonl(chunks_path(split, "musique"), chunks)
        write_jsonl(questions_path(split, "musique"), questions)
        summaries[split] = stats
        print(json.dumps(stats, indent=2))
    (RESULTS / "musique_data_stats.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
