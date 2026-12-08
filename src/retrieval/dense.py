"""Dense retriever using sentence-transformers (all-MiniLM-L6-v2) and FAISS.

Retrieval is per paper: each question searches only chunks belonging to its paper.
Embeddings are cached in indexes/dense_<split>.npz for instant subsequent runs.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.paths import INDEXES
from src.retrieval.base import load_chunks_by_paper

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_sentence_transformer(model_name: str = DEFAULT_MODEL_NAME, device: str | None = None) -> SentenceTransformer:
    if device is None:
        device = get_default_device()
    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device=device)


class DenseRetriever:
    """Per-paper dense retriever using sentence-transformers and FAISS IndexFlatIP."""

    def __init__(
        self,
        chunks_by_paper: dict[str, list[dict]],
        model_name: str = DEFAULT_MODEL_NAME,
        index_path: str | Path | None = None,
        device: str | None = None,
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.device = device or get_default_device()
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None
        self._query_cache: dict[str, np.ndarray] = {}

        self.paper_chunk_ids: dict[str, list[str]] = {}
        self.paper_indices: dict[str, faiss.IndexFlatIP] = {}

        self._build_indices(chunks_by_paper, index_path)

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = load_sentence_transformer(self.model_name, self.device)
        return self._model

    def _build_indices(
        self,
        chunks_by_paper: dict[str, list[dict]],
        index_path: str | Path | None,
    ) -> None:
        index_file = Path(index_path) if index_path else None

        if index_file and index_file.exists():
            data = np.load(index_file)
            loaded_cids = data["chunk_ids"].tolist()
            loaded_pids = data["paper_ids"].tolist()
            loaded_embs = data["embeddings"].astype(np.float32)

            by_paper_cids: dict[str, list[str]] = defaultdict(list)
            by_paper_embs: dict[str, list[np.ndarray]] = defaultdict(list)
            for cid, pid, emb in zip(loaded_cids, loaded_pids, loaded_embs):
                by_paper_cids[pid].append(cid)
                by_paper_embs[pid].append(emb)

            for pid in by_paper_cids:
                self.paper_chunk_ids[pid] = by_paper_cids[pid]
                mat = np.stack(by_paper_embs[pid]).astype(np.float32)
                index = faiss.IndexFlatIP(mat.shape[1])
                index.add(mat)
                self.paper_indices[pid] = index
            return

        # Flatten chunks for batched encoding
        all_chunks = []
        for pid, chunks in chunks_by_paper.items():
            for c in chunks:
                all_chunks.append(c)

        if not all_chunks:
            return

        chunk_ids = [c["chunk_id"] for c in all_chunks]
        paper_ids = [c["paper_id"] for c in all_chunks]
        texts = [c.get("text", "") for c in all_chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        if index_file:
            index_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                index_file,
                chunk_ids=np.array(chunk_ids),
                paper_ids=np.array(paper_ids),
                embeddings=embeddings,
            )

        # Build per-paper FAISS indices
        by_paper_cids = defaultdict(list)
        by_paper_embs = defaultdict(list)
        for cid, pid, emb in zip(chunk_ids, paper_ids, embeddings):
            by_paper_cids[pid].append(cid)
            by_paper_embs[pid].append(emb)

        for pid in by_paper_cids:
            self.paper_chunk_ids[pid] = by_paper_cids[pid]
            mat = np.stack(by_paper_embs[pid]).astype(np.float32)
            index = faiss.IndexFlatIP(mat.shape[1])
            index.add(mat)
            self.paper_indices[pid] = index

    @classmethod
    def from_split(
        cls,
        split: str,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        batch_size: int = 64,
        dataset: str = "qasper",
    ) -> DenseRetriever:
        chunks = load_chunks_by_paper(split, dataset)
        suffix = split if dataset == "qasper" else f"{dataset}_{split}"
        index_path = INDEXES / f"dense_{suffix}.npz"
        return cls(
            chunks,
            model_name=model_name,
            index_path=index_path,
            device=device,
            batch_size=batch_size,
        )

    def precompute_queries(self, questions: Sequence[str | dict]) -> None:
        """Precompute and cache query embeddings in batch for faster retrieval."""
        texts_to_encode = []
        for item in questions:
            q_text = item["question"] if isinstance(item, dict) else item
            if q_text not in self._query_cache:
                texts_to_encode.append(q_text)

        if not texts_to_encode:
            return

        unique_texts = list(dict.fromkeys(texts_to_encode))
        embs = self.model.encode(
            unique_texts,
            batch_size=self.batch_size,
            show_progress_bar=len(unique_texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        for text, emb in zip(unique_texts, embs):
            self._query_cache[text] = emb

    def retrieve(self, question: str, paper_id: str, k: int = 50) -> list[tuple[str, float]]:
        """Return up to k (chunk_id, score) pairs for paper_id, highest similarity first."""
        if paper_id not in self.paper_indices:
            return []

        cids = self.paper_chunk_ids[paper_id]
        if not cids:
            return []

        if question in self._query_cache:
            q_emb = self._query_cache[question].reshape(1, -1)
        else:
            q_emb = self.model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)
            self._query_cache[question] = q_emb[0]

        k_search = min(k, len(cids))
        scores, idxs = self.paper_indices[paper_id].search(q_emb, k_search)

        return [
            (cids[idx], float(scores[0][i]))
            for i, idx in enumerate(idxs[0])
            if idx != -1
        ]
