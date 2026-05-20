"""openFDA tools: drug adverse events and recall lookups with timeout + retry."""

from __future__ import annotations

import requests
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

OPENFDA_EVENT_URL = "https://api.fda.gov/drug/event.json"
OPENFDA_RECALL_URL = "https://api.fda.gov/drug/enforcement.json"
REQUEST_TIMEOUT = 10
USER_AGENT = "patient-triage-agent/0.1 (educational; +https://example.local)"


class _OpenFDAError(Exception):
    pass


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    reraise=True,
)
def _openfda_get(url: str, params: dict) -> dict:
    resp = requests.get(
        url, params=params, timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    # openFDA returns 404 with a NOT_FOUND error when no matches exist — that's a
    # legitimate empty result, not a transport failure. Surface it as {} so callers
    # can render "no events found" without retrying.
    if resp.status_code == 404:
        return {}
    resp.raise_for_status()
    return resp.json()


def _summarize_event(event: dict) -> str:
    date = event.get("receivedate", "?")
    serious = "SERIOUS" if event.get("serious") == "1" else "non-serious"
    death = " (DEATH)" if event.get("seriousnessdeath") == "1" else ""
    hospitalization = " (HOSPITALIZED)" if event.get("seriousnesshospitalization") == "1" else ""
    reactions = []
    for p in (event.get("patient", {}) or {}).get("reaction", []) or []:
        r = p.get("reactionmeddrapt")
        if r:
            reactions.append(r)
    react_str = ", ".join(reactions[:6]) if reactions else "no reactions listed"
    return f"  - {date} [{serious}{death}{hospitalization}] {react_str}"


def _summarize_recall(rec: dict) -> str:
    date = rec.get("recall_initiation_date", "?")
    cls = rec.get("classification", "?")
    reason = rec.get("reason_for_recall") or "(no reason given)"
    product = rec.get("product_description") or "?"
    if len(product) > 120:
        product = product[:120].rstrip() + "..."
    if len(reason) > 200:
        reason = reason[:200].rstrip() + "..."
    return f"  - {date} [{cls}] {product}\n    reason: {reason}"


@tool
def openfda_adverse_events(drug_name: str, limit: int = 5) -> str:
    """Look up FDA adverse event reports (FAERS) for a specific drug.

    Use this when a patient names a specific medication and you need to know what
    serious side effects have been reported, especially when their current symptoms
    might be drug-related. Returns the most recent reports including date,
    seriousness flags, and reported reactions.

    Args:
        drug_name: Generic or brand name of the drug (e.g., "metformin",
            "acetaminophen", "lisinopril").
        limit: Max number of reports to return (1-10). Default 5.

    Returns:
        A bulleted summary of adverse event reports, or "No adverse event reports
        found" if none. May return a transport error string if the API is unreachable.
    """
    limit = max(1, min(int(limit), 10))
    params = {
        "search": f'patient.drug.openfda.generic_name:"{drug_name.lower()}"',
        "limit": limit,
    }
    try:
        data = _openfda_get(OPENFDA_EVENT_URL, params)
    except Exception as exc:  # noqa: BLE001
        return f"openFDA adverse-events lookup failed: {type(exc).__name__}: {exc}"

    results = data.get("results", [])
    if not results:
        return f"No adverse event reports found for {drug_name!r}."
    lines = [f"openFDA adverse event reports for {drug_name!r} (top {len(results)}):"]
    lines.extend(_summarize_event(r) for r in results)
    return "\n".join(lines)


@tool
def openfda_recalls(drug_name: str, limit: int = 5) -> str:
    """Look up FDA drug recalls and enforcement actions for a specific drug.

    Use this when checking whether a patient's medication has been recalled,
    especially if they describe unusual symptoms after starting a new batch.
    Classification I = highest risk (death/serious injury possible), II = temporary
    or reversible adverse health consequences, III = unlikely to cause adverse health
    consequences.

    Args:
        drug_name: Generic or brand name of the drug.
        limit: Max number of recalls to return (1-10). Default 5.

    Returns:
        A bulleted summary of recalls, or "No recalls found" if none. May return a
        transport error string if the API is unreachable.
    """
    limit = max(1, min(int(limit), 10))
    params = {
        "search": f'openfda.generic_name:"{drug_name.lower()}"',
        "limit": limit,
    }
    try:
        data = _openfda_get(OPENFDA_RECALL_URL, params)
    except Exception as exc:  # noqa: BLE001
        return f"openFDA recalls lookup failed: {type(exc).__name__}: {exc}"

    results = data.get("results", [])
    if not results:
        return f"No recalls found for {drug_name!r}."
    lines = [f"openFDA recalls for {drug_name!r} (top {len(results)}):"]
    lines.extend(_summarize_recall(r) for r in results)
    return "\n".join(lines)
