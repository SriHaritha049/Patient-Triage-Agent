"""Sanity-check hybrid retrieval against the medical_kb ChromaDB collection."""

from __future__ import annotations

from retrieval import hybrid_search

TOP_K = 3
PREVIEW_CHARS = 240

QUERIES = [
    "fever 102 degrees with rash for 3 days",
    "crushing chest pain radiating to left arm",
    "I take metformin and feel shaky",
    "mild headache from staring at screen",
    "fever and stiff neck",
]


def preview(text: str, n: int = PREVIEW_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rstrip() + "..."


def fmt(score: float | None, spec: str = ".4f") -> str:
    return f"{score:{spec}}" if score is not None else "  n/a "


def main() -> None:
    for q in QUERIES:
        print("=" * 80)
        print(f"QUERY: {q}")
        print("=" * 80)
        for rank, r in enumerate(hybrid_search(q, k=TOP_K), 1):
            print(
                f"\n[{rank}] topic={r['topic']!r}  source={r['source']}  "
                f"rrf={fmt(r['rrf_score'])}  dense={fmt(r['dense_score'])}  "
                f"bm25={fmt(r['bm25_score'])}"
            )
            print(f"    url:  {r['source_url']}")
            print(f"    text: {preview(r['text'])}")
        print()


if __name__ == "__main__":
    main()
