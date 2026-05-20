"""Scrape topics from data/topics.md, chunk, embed, and index into ChromaDB."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import chromadb
import ollama
import requests
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
TOPICS_FILE = REPO_ROOT / "data" / "topics.md"
CHROMA_PATH = str(REPO_ROOT / "chroma_db")
COLLECTION_NAME = "medical_kb"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 75
MIN_CHUNK_CHARS = 100
MIN_STOPWORD_RATIO = 0.15
REQUEST_TIMEOUT = 30
USER_AGENT = "patient-triage-agent/0.1 (educational; +https://example.local)"

URL_RE = re.compile(r"https?://[^\s|)]+")

# Class-name substrings that indicate nav/menu/share/footer junk.
# Order matters only for readability; substring match is used.
JUNK_CLASS_NEEDLES = (
    "menu",
    "breadcrumb",
    "sidebar",
    "skip",
    "page-share",
    "page-content-sources",
    "cdc-footer",
    "cdc-megamenu",
    "cdc-mobile-menu",
    "cdc-header",
    "cdc-page-to-top",
    "site-footer",
    "secondarynav",
)
# Hyphen-token matches: class is junk if any hyphen-separated token is in this set.
# Intentionally excludes "list" — bare "list" tokens appear in content classes
# (CDC's `nested-list`, MedlinePlus's `bulletlist`); nav variants like `nav-list`
# are still caught via the `nav` token, and `more-links` via `links`.
JUNK_HYPHEN_TOKENS = frozenset({"nav", "links", "menu", "toc"})
# Whole-class exact matches (lowercase).
JUNK_EXACT_CLASSES = frozenset({"nav", "navigation", "links", "more-links", "nav-list"})
# Classes that contain a junk needle but ARE real content — never strip these.
ALLOW_CLASSES = frozenset({"bulletlist", "nested-list"})

# Line-level annotation patterns dropped after text extraction.
ANNOTATION_PATTERNS = [
    re.compile(r"^Also in Spanish\b.*$", re.I),
    re.compile(r"^- ?PDF$", re.I),
    re.compile(r"^PDF$", re.I),
    re.compile(r"^Español$", re.I),
    re.compile(r"^\([^)]*(?:Library of Medicine|Centers for Disease Control|"
               r"Institutes? of Health|Institute|Foundation|Association|Society|"
               r"Academy|Hospital|University|Clinic|College|Department)[^)]*\)$", re.I),
    re.compile(r"^On This Page$", re.I),
    re.compile(r"^Print$|^Share$|^Facebook$|^LinkedIn$|^Twitter$|^Syndicate$|^Email$"),
    re.compile(r"^Content Source:.*$", re.I),
]

# Stopwords used to detect prose vs. citation-list chunks.
STOPWORDS = frozenset(
    "the a an is are was were be been being in on of and or to with for from at "
    "as by this that these those it you your we our they them their have has had "
    "can will should would could may might must do does did not no if when while "
    "because about into over under after before than then there here which who whom".split()
)


def parse_topics(path: Path) -> list[dict]:
    """Parse the markdown tables into [{topic, url, source}, ...]."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]

        if not cells or cells[0].lower() == "topic" or set(cells[0]) <= set("-: "):
            continue
        topic = cells[0]
        if not topic or topic.startswith("---"):
            continue
        for cell in cells[1:]:
            for url in URL_RE.findall(cell):
                url = url.rstrip(".,;)")
                source = source_from_url(url)
                if source is None:
                    continue
                key = (topic, url)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"topic": topic, "url": url, "source": source})
    return rows


def source_from_url(url: str) -> str | None:
    host = urlparse(url).netloc.lower()
    if "medlineplus.gov" in host:
        return "medlineplus"
    if "cdc.gov" in host:
        return "cdc"
    return None


def fetch_html(url: str) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.text


def _is_junk_class(cls: str) -> bool:
    lc = cls.lower()
    if lc in ALLOW_CLASSES:
        return False
    if lc in JUNK_EXACT_CLASSES:
        return True
    if any(needle in lc for needle in JUNK_CLASS_NEEDLES):
        return True
    if any(tok in JUNK_HYPHEN_TOKENS for tok in lc.split("-")):
        return True
    return False


def _strip_junk(root) -> None:
    """Decompose nav/menu/share/footer subtrees and tags within `root` in place."""
    for tag in root(["script", "style", "noscript", "nav", "header", "footer",
                     "aside", "form", "button", "svg", "iframe"]):
        tag.decompose()
    for el in list(root.find_all(attrs={"role": ["navigation", "banner", "contentinfo", "search"]})):
        if el.parent is None:
            continue
        el.decompose()
    for el in list(root.find_all(class_=True)):
        if el.parent is None:  # already detached by an ancestor's decompose()
            continue
        classes = el.get("class") or []
        if any(_is_junk_class(c) for c in classes):
            el.decompose()
    # MedlinePlus wraps source attributions in <span class="orgs"> — drop those inline
    # so the surrounding line doesn't keep a dangling "(Organization Name)".
    for sp in list(root.find_all("span", class_="orgs")):
        if sp.parent is None:
            continue
        sp.decompose()


def _drop_annotation_lines(text: str) -> str:
    out: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            out.append("")
            continue
        if any(p.match(s) for p in ANNOTATION_PATTERNS):
            continue
        out.append(s)
    return "\n".join(out)


def clean_html(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    host = urlparse(url).netloc.lower()

    if "medlineplus.gov" in host:
        # Topic pages have a single #topic-summary block; the rest is link directories.
        # Encyclopedia / druginfo pages have no #topic-summary — fall back to <article>.
        ts = soup.select_one("#topic-summary")
        if ts:
            root = BeautifulSoup(str(ts), "html.parser")
        else:
            container = soup.select_one("article") or soup.body or soup
            root = BeautifulSoup(str(container), "html.parser")
    elif "cdc.gov" in host:
        container = soup.select_one("main") or soup.select_one("article") or soup.body or soup
        root = BeautifulSoup(str(container), "html.parser")
    else:
        root = BeautifulSoup(str(soup.body or soup), "html.parser")

    _strip_junk(root)
    text = root.get_text(separator="\n")
    text = _drop_annotation_lines(text)

    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if not text:
        return []
    step = size - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than size")
    chunks: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


def looks_like_content(chunk: str) -> bool:
    """Drop chunks that are too short or dominated by proper-noun citation lists."""
    if len(chunk) < MIN_CHUNK_CHARS:
        return False
    words = re.findall(r"[A-Za-z']+", chunk.lower())
    if len(words) < 20:
        return False
    stop_count = sum(1 for w in words if w in STOPWORDS)
    return (stop_count / len(words)) >= MIN_STOPWORD_RATIO


def chunk_id(url: str, idx: int) -> str:
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    return f"{digest}-{idx:04d}"


def embed(text: str) -> list[float]:
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def ingest(force: bool = False) -> None:
    rows = parse_topics(TOPICS_FILE)
    print(f"Parsed {len(rows)} topic/URL pairs from {TOPICS_FILE.name}")
    if force:
        print("Force mode: existing chunks for each URL will be deleted and re-indexed.")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    total_added = 0
    total_skipped_urls = 0
    total_dropped_chunks = 0

    for i, row in enumerate(rows, 1):
        url = row["url"]
        topic = row["topic"]
        source = row["source"]

        existing = collection.get(where={"source_url": url}, limit=1)
        already_indexed = bool(existing.get("ids"))

        if already_indexed and not force:
            print(f"[{i}/{len(rows)}] skip (already indexed): {topic} :: {url}")
            total_skipped_urls += 1
            continue

        action = "reindex" if already_indexed else "fetch"
        print(f"[{i}/{len(rows)}] {action}: {topic} :: {url}")

        try:
            html = fetch_html(url)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! fetch failed: {exc}", file=sys.stderr)
            continue

        text = clean_html(html, url)
        raw_chunks = chunk_text(text)
        chunks = [c for c in raw_chunks if looks_like_content(c)]
        dropped = len(raw_chunks) - len(chunks)
        total_dropped_chunks += dropped
        if not chunks:
            print(f"  ! no content extracted (raw chunks: {len(raw_chunks)}, all filtered)",
                  file=sys.stderr)
            continue

        if already_indexed:
            collection.delete(where={"source_url": url})

        ids = [chunk_id(url, j) for j in range(len(chunks))]
        metadatas = [
            {"topic": topic, "source": source, "source_url": url, "chunk_index": j}
            for j in range(len(chunks))
        ]
        embeddings: list[list[float]] = []
        for chunk in chunks:
            try:
                embeddings.append(embed(chunk))
            except Exception as exc:  # noqa: BLE001
                print(f"  ! embed failed: {exc}", file=sys.stderr)
                embeddings = []
                break
        if not embeddings:
            continue

        collection.upsert(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        total_added += len(chunks)
        msg = f"  + indexed {len(chunks)} chunks"
        if dropped:
            msg += f" (dropped {dropped} low-quality)"
        print(msg)
        time.sleep(0.5)

    print(
        f"\nDone. URLs skipped: {total_skipped_urls}. "
        f"Chunks added: {total_added}. Low-quality chunks filtered: {total_dropped_chunks}. "
        f"Collection size: {collection.count()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Re-index URLs that already exist (delete old chunks, scrape, re-embed).")
    args = parser.parse_args()
    ingest(force=args.force)
