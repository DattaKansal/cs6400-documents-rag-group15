"""QASPER loading, paragraph-level chunking, and gold-evidence mapping.

Chunk ids: "{paper_id}::{sec_idx}::{para_idx}" for paragraphs, "{paper_id}::fig::{i}" for captions.
Evidence strings are matched exact -> containment -> fuzzy. Section-heading evidence is skipped,
and an annotator set with any unmapped string is dropped.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from src.paths import DATA_RAW

RAW_FILES = {"train": "qasper-train-v0.3.json", "val": "qasper-dev-v0.3.json",
             "test": "qasper-test-v0.3.json"}
FLOAT_PREFIX = "FLOAT SELECTED:"
FUZZY_THRESHOLD = 90
CAPTION_SECTION = "Figures and Tables"


def load_raw(split: str) -> dict:
    with open(DATA_RAW / RAW_FILES[split], encoding="utf-8") as f:
        return json.load(f)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_paper(paper_id: str, paper: dict) -> list[dict]:
    chunks = []
    position = 0
    for sec_idx, sec in enumerate(paper["full_text"]):
        section = sec.get("section_name") or ""
        for para_idx, para in enumerate(sec["paragraphs"]):
            if not para or not para.strip():
                continue
            chunks.append({
                "chunk_id": f"{paper_id}::{sec_idx}::{para_idx}",
                "paper_id": paper_id,
                "section": section,
                "position": position,
                "type": "paragraph",
                "text": para.strip(),
            })
            position += 1
    for i, fig in enumerate(paper.get("figures_and_tables", [])):
        caption = (fig.get("caption") or "").strip()
        if not caption:
            continue
        chunks.append({
            "chunk_id": f"{paper_id}::fig::{i}",
            "paper_id": paper_id,
            "section": CAPTION_SECTION,
            "position": position,
            "type": "caption",
            "text": caption,
        })
        position += 1
    return chunks


@dataclass
class EvidenceMapper:
    """Maps evidence strings of one paper onto that paper's chunk ids."""

    chunks: list[dict]
    headings: set[str] = field(default_factory=set)
    stats: Counter = field(default_factory=Counter)

    def __post_init__(self):
        self._by_type = {"paragraph": [], "caption": []}
        for c in self.chunks:
            self._by_type[c["type"]].append(c)
        self._norm = {t: [normalize(c["text"]) for c in cs] for t, cs in self._by_type.items()}
        self._exact = {t: {n: c["chunk_id"] for n, c in zip(self._norm[t], cs)}
                       for t, cs in self._by_type.items()}

    def is_heading(self, evidence: str) -> bool:
        if normalize(evidence) in self.headings:
            self.stats["heading_skipped"] += 1
            return True
        return False

    def map(self, evidence: str) -> str | None:
        if evidence.startswith(FLOAT_PREFIX):
            kind, text = "caption", evidence[len(FLOAT_PREFIX):]
        else:
            kind, text = "paragraph", evidence
        target = normalize(text)
        if not target:
            self.stats["empty"] += 1
            return None

        cid = self._exact[kind].get(target)
        if cid:
            self.stats["exact"] += 1
            return cid

        norms, cands = self._norm[kind], self._by_type[kind]
        contained = [i for i, n in enumerate(norms) if target in n or (len(n) > 20 and n in target)]
        if len(contained) == 1:
            self.stats["contained"] += 1
            return cands[contained[0]]["chunk_id"]

        if norms:
            best = process.extractOne(target, norms, scorer=fuzz.ratio)
            if best and best[1] >= FUZZY_THRESHOLD:
                self.stats["fuzzy"] += 1
                return cands[best[2]]["chunk_id"]

        self.stats["unmapped"] += 1
        return None


def answer_type(answer: dict) -> str:
    """Official QASPER answer-type labels."""
    if answer["unanswerable"]:
        return "none"
    if answer["yes_no"] is not None:
        return "boolean"
    if answer["extractive_spans"]:
        return "extractive"
    return "abstractive"


def build_split(split: str) -> tuple[list[dict], list[dict], dict]:
    """Returns (chunks, questions, stats). Keeps questions with >= 1 usable evidence set."""
    raw = load_raw(split)
    all_chunks, questions = [], []
    map_stats: Counter = Counter()
    q_stats: Counter = Counter()

    for paper_id, paper in raw.items():
        chunks = chunk_paper(paper_id, paper)
        all_chunks.extend(chunks)
        headings = {normalize(sec.get("section_name") or "") for sec in paper["full_text"]} - {""}
        mapper = EvidenceMapper(chunks, headings)

        for qa in paper["qas"]:
            q_stats["questions_total"] += 1
            evidence_sets, types = [], []
            for ann in qa["answers"]:
                a = ann["answer"]
                if a["unanswerable"]:
                    q_stats["annotations_unanswerable"] += 1
                    continue
                strings = [e for e in a["evidence"] if e and e.strip() and not mapper.is_heading(e)]
                if not strings:
                    q_stats["annotations_no_evidence"] += 1
                    continue
                ids = [mapper.map(e) for e in strings]
                if any(i is None for i in ids):
                    q_stats["annotations_dropped_unmapped"] += 1
                    continue
                evidence_sets.append(list(dict.fromkeys(ids)))
                types.append(answer_type(a))
                q_stats["annotations_kept"] += 1

            if not evidence_sets:
                q_stats["questions_excluded"] += 1
                continue
            questions.append({
                "question_id": qa["question_id"],
                "paper_id": paper_id,
                "question": qa["question"],
                "answer_type": Counter(types).most_common(1)[0][0],
                "evidence_sets": evidence_sets,
                "is_multi": all(len(s) >= 2 for s in evidence_sets),
            })
        map_stats.update(mapper.stats)

    n_strings = sum(v for k, v in map_stats.items() if k != "heading_skipped")
    stats = {
        "split": split,
        "papers": len(raw),
        "chunks": len(all_chunks),
        "paragraph_chunks": sum(c["type"] == "paragraph" for c in all_chunks),
        "caption_chunks": sum(c["type"] == "caption" for c in all_chunks),
        "evidence_strings": n_strings,
        "evidence_mapping": dict(map_stats),
        "evidence_mapping_rate": round(1 - map_stats["unmapped"] / n_strings, 4) if n_strings else None,
        **dict(q_stats),
        "questions_eval": len(questions),
        "questions_single": sum(not q["is_multi"] for q in questions),
        "questions_multi": sum(q["is_multi"] for q in questions),
        "answer_types": dict(Counter(q["answer_type"] for q in questions)),
    }
    return all_chunks, questions, stats
