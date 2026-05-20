"""Hybrid dense + BM25 retrieval with reciprocal rank fusion over medical_kb."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import ollama
from rank_bm25 import BM25Okapi

REPO_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(REPO_ROOT / "chroma_db")
COLLECTION_NAME = "medical_kb"
EMBED_MODEL = "nomic-embed-text"

RRF_K = 60         
CANDIDATE_POOL = 50  

_state: dict[str, Any] = {}


def _tokenize(text: str) -> list[str]:
    """Basic whitespace + lowercase tokenizer, no stemming."""
    return text.lower().split()


def _ensure_initialized() -> None:
    """Build the in-memory BM25 index from all chunks in the collection (once)."""
    if _state:
        return
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    data = collection.get()
    ids: list[str] = data["ids"]
    docs: list[str] = data["documents"]
    metas: list[dict] = data["metadatas"]
    if not ids:
        raise RuntimeError(
            f"Collection {COLLECTION_NAME!r} is empty at {CHROMA_PATH}. "
            "Run `python src/ingest.py` first."
        )
    tokenized_corpus = [_tokenize(d) for d in docs]
    _state.update(
        collection=collection,
        ids=ids,
        docs=docs,
        metas=metas,
        id_to_idx={cid: i for i, cid in enumerate(ids)},
        bm25=BM25Okapi(tokenized_corpus),
    )


def _embed(text: str) -> list[float]:
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def hybrid_search(query: str, k: int = 5) -> list[dict]:
    """Return top-k chunks ranked by RRF over dense + BM25.

    Each result has keys: text, topic, source, source_url,
    dense_score (Chroma distance — lower is closer),
    bm25_score (higher is more relevant),
    rrf_score (higher is better; the value used for ordering).
    A score is None if the chunk wasn't in that retriever's candidate pool.
    """
    _ensure_initialized()
    collection = _state["collection"]
    ids: list[str] = _state["ids"]
    docs: list[str] = _state["docs"]
    metas: list[dict] = _state["metas"]
    id_to_idx: dict[str, int] = _state["id_to_idx"]
    bm25: BM25Okapi = _state["bm25"]

    pool = max(CANDIDATE_POOL, k * 4)

    # --- Dense ---
    dense_out = collection.query(
        query_embeddings=[_embed(query)],
        n_results=min(pool, len(ids)),
    )
    dense_ids: list[str] = dense_out["ids"][0]
    dense_dists: list[float] = dense_out["distances"][0]
    dense_scores = {cid: float(d) for cid, d in zip(dense_ids, dense_dists)}
    dense_ranks = {cid: rank for rank, cid in enumerate(dense_ids, start=1)}

    # --- BM25 ---
    bm25_all = bm25.get_scores(_tokenize(query))
    top_bm25 = sorted(enumerate(bm25_all), key=lambda x: x[1], reverse=True)[:pool]
    bm25_scores = {ids[idx]: float(s) for idx, s in top_bm25}
    bm25_ranks = {ids[idx]: rank for rank, (idx, _) in enumerate(top_bm25, start=1)}

    # --- Reciprocal Rank Fusion ---
    candidates = set(dense_ranks) | set(bm25_ranks)
    fused: list[tuple[str, float]] = []
    for cid in candidates:
        score = 0.0
        if cid in dense_ranks:
            score += 1.0 / (RRF_K + dense_ranks[cid])
        if cid in bm25_ranks:
            score += 1.0 / (RRF_K + bm25_ranks[cid])
        fused.append((cid, score))
    fused.sort(key=lambda x: x[1], reverse=True)

    results: list[dict] = []
    for cid, rrf in fused[:k]:
        idx = id_to_idx[cid]
        meta = metas[idx] or {}
        results.append({
            "text": docs[idx],
            "topic": meta.get("topic"),
            "source": meta.get("source"),
            "source_url": meta.get("source_url"),
            "dense_score": dense_scores.get(cid),
            "bm25_score": bm25_scores.get(cid),
            "rrf_score": rrf,
        })
    return results
