"""Dump every chunk for a given topic from the medical_kb ChromaDB collection."""

from __future__ import annotations

from pathlib import Path

import chromadb

REPO_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(REPO_ROOT / "chroma_db")
COLLECTION_NAME = "medical_kb"
TOPIC = "Meningitis"


def main() -> None:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    result = collection.get(where={"topic": TOPIC})
    ids = result.get("ids", [])
    docs = result.get("documents", [])
    metas = result.get("metadatas", [])

    rows = list(zip(ids, docs, metas))
    rows.sort(key=lambda r: (r[2].get("source_url", ""), r[2].get("chunk_index", 0)))

    print(f"Topic: {TOPIC}")
    print(f"Total chunks: {len(rows)}")
    if rows:
        urls = sorted({m.get("source_url", "?") for _, _, m in rows})
        print(f"Source URLs ({len(urls)}):")
        for u in urls:
            print(f"  - {u}")
    print()

    for i, (cid, doc, meta) in enumerate(rows, 1):
        print("=" * 80)
        print(f"[{i}/{len(rows)}] id={cid}")
        print(f"  topic:      {meta.get('topic', '?')}")
        print(f"  source:     {meta.get('source', '?')}")
        print(f"  source_url: {meta.get('source_url', '?')}")
        print(f"  chunk_idx:  {meta.get('chunk_index', '?')}")
        print("-" * 80)
        print(doc)
        print()


if __name__ == "__main__":
    main()
