"""kb_search: hybrid retrieval over the MedlinePlus + CDC knowledge base."""

from __future__ import annotations

from langchain_core.tools import tool

from retrieval import hybrid_search

MAX_SNIPPET_CHARS = 400


def _format_results(results: list[dict]) -> str:
    if not results:
        return "NO RESULTS. The knowledge base returned nothing for this query."
    lines: list[str] = []
    for i, r in enumerate(results, 1):
        text = " ".join(r["text"].split())
        if len(text) > MAX_SNIPPET_CHARS:
            text = text[:MAX_SNIPPET_CHARS].rstrip() + "..."
        lines.append(
            f"[{i}] topic={r['topic']!r} source={r['source']} url={r['source_url']}\n"
            f"    {text}"
        )
    return "\n".join(lines)


@tool
def kb_search(query: str, k: int = 5) -> str:
    """Search the medical knowledge base (MedlinePlus + CDC) for symptom and condition guidance.

    Use this tool to find evidence about a patient's symptoms BEFORE deciding on a
    routing tier (self_care, routine_nurse, same_day_nurse, urgent). Do NOT use this
    tool when the patient's message matches a red-flag emergency pattern — route to
    emergency immediately instead.

    Args:
        query: A focused search query describing the patient's symptoms or condition
            (e.g., "persistent cough with mild fever", "metformin side effects").
        k: Number of chunks to return. Default 5. Use a smaller k (2-3) for narrow
            queries, larger (5-7) for broad differential questions.

    Returns:
        A numbered list of retrieved chunks, each with topic, source, URL, and an
        excerpt of the chunk text. Use the URL values to populate the `citations`
        field of your TriageResponse.
    """
    results = hybrid_search(query, k=k)
    return _format_results(results)
