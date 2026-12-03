"""Build processed chunks/questions for train, val, test and tune, a 20-question sample, and data stats."""
import json
import random

from src.data.qasper import build_split
from src.io_utils import write_jsonl
from src.paths import DATA_SAMPLE, RESULTS, chunks_path, questions_path

TUNE_SIZE = 300
SAMPLE_SIZE = 20
SEED = 6400


def main():
    all_stats = {}
    for split in ("train", "val", "test"):
        chunks, questions, stats = build_split(split)
        write_jsonl(chunks_path(split), chunks)
        write_jsonl(questions_path(split), questions)
        all_stats[split] = stats

        if split == "train":
            tune = random.Random(SEED).sample(questions, TUNE_SIZE)
            write_jsonl(questions_path("tune"), tune)
            all_stats["tune"] = {
                "questions_eval": len(tune),
                "questions_multi": sum(q["is_multi"] for q in tune),
                "seed": SEED,
            }
        elif split == "val":
            sample = random.Random(SEED).sample(questions, SAMPLE_SIZE)
            papers = {q["paper_id"] for q in sample}
            write_jsonl(DATA_SAMPLE / "qasper_val_sample_questions.jsonl", sample)
            write_jsonl(DATA_SAMPLE / "qasper_val_sample_chunks.jsonl",
                        [c for c in chunks if c["paper_id"] in papers])

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_stats.json").write_text(json.dumps(all_stats, indent=2))

    for split, s in all_stats.items():
        if split == "tune":
            print(f"[tune] {s['questions_eval']} questions sampled from train "
                  f"({s['questions_multi']} multi-evidence), seed={s['seed']}")
            continue
        print(f"[{split}] papers={s['papers']} chunks={s['chunks']} "
              f"(paragraphs={s['paragraph_chunks']}, captions={s['caption_chunks']})")
        print(f"[{split}] questions: total={s['questions_total']} eval={s['questions_eval']} "
              f"(single={s['questions_single']}, multi={s['questions_multi']}) "
              f"excluded={s['questions_excluded']}")
        print(f"[{split}] evidence strings={s['evidence_strings']} mapping={s['evidence_mapping']} "
              f"rate={s['evidence_mapping_rate']}")


if __name__ == "__main__":
    main()
