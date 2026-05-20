"""LangGraph state graph for the patient triage workflow.

Nodes
-----
    triage          ReAct agent (qwen2.5:7b + tools + structured TriageResponse).
                    Wraps langgraph.prebuilt.create_react_agent so we keep the
                    proven ReAct loop but expose it as one node in a larger graph.
    nurse_callback  A second LLM with a different prompt that simulates the
                    post-escalation nurse callback. Fires only when the triage
                    agent routes to a nurse tier (routine/same_day/urgent).
                    Writes a handoff record to data/handoffs/.

Topology
--------
    START -> triage -> (severity == self_care or emergency)? -> END
                    \\-> nurse_callback -> END
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from prompts import (
    ClinicalNote,
    NURSE_SYSTEM_PROMPT,
    NurseResponse,
    RED_FLAG_CLASSIFIER_PROMPT,
    RedFlagClassification,
    SCRIBE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    Citation,
    TriageResponse,
)
from tools import ALL_TOOLS
from tools.emergency import route_to_emergency

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDOFFS_DIR = REPO_ROOT / "data" / "handoffs"
PATIENT_RECORDS_DIR = REPO_ROOT / "data" / "patient_records"

MODEL_NAME = "qwen2.5:7b-instruct"
TEMPERATURE = 0.0
MAX_ITERATIONS = 8
INNER_RECURSION_LIMIT = MAX_ITERATIONS * 2 + 4
OUTER_RECURSION_LIMIT = 20  # 5 outer nodes; cap is generous safety margin

NURSE_TRIGGER_SEVERITIES = {"routine_nurse", "same_day_nurse", "urgent"}


# ----------------------------------------------------------------------------
# Citation safety net (used by triage_node before returning)
# ----------------------------------------------------------------------------

_KB_RESULT_RE = re.compile(
    r"\[\d+\]\s+topic=(?P<topic>[\'\"]).*?(?P=topic)\s+"
    r"source=(?P<source>\S+)\s+"
    r"url=(?P<url>\S+)\n"
    r"\s+(?P<snippet>[^\n]+)",
)


def _collect_kb_citations_from_trace(messages: list) -> list[Citation]:
    citations: list[Citation] = []
    seen_urls: set[str] = set()
    for msg in messages:
        if getattr(msg, "type", None) != "tool":
            continue
        if getattr(msg, "name", None) != "kb_search":
            continue
        content = msg.content or ""
        for m in _KB_RESULT_RE.finditer(content):
            url = m.group("url")
            if url in seen_urls:
                continue
            source = m.group("source").strip()
            if source not in ("medlineplus", "cdc"):
                continue
            snippet = m.group("snippet").strip()
            if len(snippet) > 280:
                snippet = snippet[:280].rstrip() + "..."
            citations.append(Citation(source=source, url=url, snippet=snippet))
            seen_urls.add(url)
    return citations


# ----------------------------------------------------------------------------
# Guardrails (post-processors that run after triage_node)
# ----------------------------------------------------------------------------

# Regex catches "take 500mg", "500 mg twice daily", "two pills", explicit dosages.
_DOSAGE_RE = re.compile(
    r"\b\d{1,4}\s?(?:mg|mcg|g|ml|cc|iu|units?|tablets?|pills?|capsules?)\b",
    re.IGNORECASE,
)
# Catches "take twice daily", "three times a day", etc.
_FREQUENCY_RE = re.compile(
    r"\b(?:once|twice|thrice|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+times?)"
    r"\s+(?:a|per)\s+(?:day|night|hour)\b",
    re.IGNORECASE,
)

# A small known-drug pattern for the "drug named but openFDA not called" check.
# Lowercased substring match on the patient query.
_KNOWN_DRUG_NAMES = (
    "metformin", "lisinopril", "ibuprofen", "acetaminophen", "tylenol",
    "advil", "aleve", "naproxen", "aspirin", "warfarin", "amlodipine",
    "atorvastatin", "simvastatin", "omeprazole", "albuterol", "prednisone",
    "amoxicillin", "azithromycin", "sertraline", "fluoxetine",
)


def _scrub_dosages(text: str) -> tuple[str, bool]:
    """Replace specific dosage / frequency mentions with a generic phrase.

    Returns (scrubbed_text, was_scrubbed).
    """
    scrubbed = _DOSAGE_RE.sub("as labeled on the package", text)
    scrubbed = _FREQUENCY_RE.sub("as labeled on the package", scrubbed)
    return scrubbed, scrubbed != text


def _count_kb_hits(messages: list) -> int:
    """Count distinct kb_search result lines across the trace."""
    seen_urls: set[str] = set()
    for msg in messages:
        if getattr(msg, "type", None) != "tool":
            continue
        if getattr(msg, "name", None) != "kb_search":
            continue
        for m in _KB_RESULT_RE.finditer(msg.content or ""):
            seen_urls.add(m.group("url"))
    return len(seen_urls)


def _openfda_called(messages: list) -> bool:
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            if tc.get("name") in ("openfda_adverse_events", "openfda_recalls"):
                return True
    return False


def _named_drugs(query: str) -> list[str]:
    q = (query or "").lower()
    return [d for d in _KNOWN_DRUG_NAMES if d in q]


def apply_guardrails(
    response: TriageResponse | None,
    query: str,
    messages: list,
) -> tuple[TriageResponse | None, list[str]]:
    """Apply three post-hoc guardrails to a TriageResponse.

    Guardrail 1: disclaimer scrub. Specific dosage or frequency mentions in
        `user_message` are replaced with "as labeled on the package."
    Guardrail 2: low-retrieval-confidence escalation. If kb_search returned no
        results AND severity is self_care, upgrade to routine_nurse.
    Guardrail 3: drug-named-but-not-checked. If the patient mentioned a known
        drug but openFDA was never called, append a note to `reasoning`.

    Returns (possibly-modified response, list of guardrail names that fired).
    """
    if response is None:
        return None, []

    fired: list[str] = []
    updates: dict[str, Any] = {}

    # Guardrail 1: scrub dosages from user_message
    new_user_msg, was_scrubbed = _scrub_dosages(response.user_message)
    if was_scrubbed:
        fired.append("disclaimer_scrub")
        updates["user_message"] = new_user_msg

    # Guardrail 2: low-retrieval-confidence
    kb_hits = _count_kb_hits(messages)
    if kb_hits == 0 and response.severity == "self_care":
        fired.append("low_retrieval_escalation")
        updates["severity"] = "routine_nurse"
        updates["action"] = "escalated_to_nurse"
        updates["reasoning"] = (
            response.reasoning + " [GUARDRAIL] No retrieval evidence found; "
            "escalating to nurse rather than recommending self_care without basis."
        )

    # Guardrail 3: drug named but openFDA not called
    drugs = _named_drugs(query)
    if drugs and not _openfda_called(messages):
        fired.append("drug_named_not_checked")
        note = (
            f" [GUARDRAIL] Patient mentioned medication ({', '.join(drugs)}) but "
            "openFDA was not consulted; clinical reviewer should consider drug "
            "context independently."
        )
        existing = updates.get("reasoning", response.reasoning)
        updates["reasoning"] = existing + note

    if not updates:
        return response, fired
    return response.model_copy(update=updates), fired


def apply_citation_safety_net(
    response: TriageResponse | None,
    messages: list,
    max_backfill: int = 3,
) -> TriageResponse | None:
    """Drop hallucinated URLs and back-fill from real kb_search results."""
    if response is None:
        return None
    real = _collect_kb_citations_from_trace(messages)
    real_urls = {c.url for c in real}
    filtered = [c for c in (response.citations or []) if c.url in real_urls]
    if not filtered and response.severity != "emergency":
        filtered = real[:max_backfill]
    if filtered == list(response.citations or []):
        return response
    return response.model_copy(update={"citations": filtered})


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------

class TriageState(TypedDict, total=False):
    query: str
    classification: str | None  # "EMERGENCY" | "PROCEED"
    triage_messages: Annotated[list, add_messages]
    triage_response: TriageResponse | None
    nurse_response: NurseResponse | None
    guardrails_fired: list[str]
    clinical_note: ClinicalNote | None


# ----------------------------------------------------------------------------
# Lazy model + agent construction
# ----------------------------------------------------------------------------

_react_agent: Any = None
_nurse_model: Any = None
_classifier_model: Any = None
_scribe_model: Any = None


def _get_scribe_model():
    global _scribe_model
    if _scribe_model is None:
        base = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)
        _scribe_model = base.with_structured_output(ClinicalNote)
    return _scribe_model


def _get_classifier_model():
    global _classifier_model
    if _classifier_model is None:
        base = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)
        _classifier_model = base.with_structured_output(RedFlagClassification)
    return _classifier_model


def _get_react_agent():
    global _react_agent
    if _react_agent is None:
        model = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)
        _react_agent = create_react_agent(
            model=model,
            tools=ALL_TOOLS,
            prompt=SYSTEM_PROMPT,
            response_format=TriageResponse,
        )
    return _react_agent


def _get_nurse_model():
    global _nurse_model
    if _nurse_model is None:
        base = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)
        _nurse_model = base.with_structured_output(NurseResponse)
    return _nurse_model


# ----------------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------------

def red_flag_classifier_node(state: TriageState) -> dict:
    """Fast-path LLM classifier. One short call, structured output: EMERGENCY or PROCEED."""
    classifier = _get_classifier_model()
    result: RedFlagClassification = classifier.invoke([
        SystemMessage(content=RED_FLAG_CLASSIFIER_PROMPT),
        HumanMessage(content=f"PATIENT QUERY:\n{state['query']}"),
    ])
    return {"classification": result.classification}


def emergency_node(state: TriageState) -> dict:
    """Direct emergency routing. Skips ReAct loop entirely.

    Invoked only when the classifier returned EMERGENCY. Calls
    `route_to_emergency` and returns a minimal TriageResponse.
    """
    query = state["query"]
    tool_result = route_to_emergency.invoke({
        "patient_summary": query,
        "reason": "Red-flag pattern detected by fast-path classifier.",
        "red_flags": ["classifier-detected red flag"],
    })
    response = TriageResponse(
        severity="emergency",
        action="routed_to_emergency",
        reasoning=(
            "Fast-path classifier matched a textbook red-flag pattern in the "
            "patient's message. Bypassed kb_search and openFDA; routed "
            "directly to emergency services."
        ),
        citations=[],
        user_message=(
            "Based on your symptoms, this looks like a medical emergency. "
            "Please call 911 or go to the nearest emergency room immediately. "
            "Do not wait."
        ),
    )
    # Synthetic message so the trace shows the tool call.
    from langchain_core.messages import AIMessage, ToolMessage
    ai_msg = AIMessage(
        content="",
        tool_calls=[{
            "name": "route_to_emergency",
            "args": {"patient_summary": query, "reason": "red-flag classifier"},
            "id": "emergency_bypass",
        }],
    )
    tool_msg = ToolMessage(content=tool_result, name="route_to_emergency",
                           tool_call_id="emergency_bypass")
    return {
        "triage_response": response,
        "triage_messages": [ai_msg, tool_msg],
    }


def triage_node(state: TriageState) -> dict:
    """Run the inner ReAct triage agent on the patient query."""
    react_agent = _get_react_agent()
    result = react_agent.invoke(
        {"messages": [HumanMessage(content=state["query"])]},
        config={"recursion_limit": INNER_RECURSION_LIMIT},
    )
    messages = result.get("messages", [])
    response = apply_citation_safety_net(result.get("structured_response"), messages)
    response, fired = apply_guardrails(response, state["query"], messages)
    return {
        "triage_messages": messages,
        "triage_response": response,
        "guardrails_fired": fired,
    }


def nurse_callback_node(state: TriageState) -> dict:
    """Simulate the post-escalation nurse callback. Logs a handoff record."""
    nurse_model = _get_nurse_model()
    triage = state["triage_response"]
    if triage is None:
        return {"nurse_response": None}

    citations_block = "\n".join(
        f"- [{c.source}] {c.url}\n    \"{c.snippet}\""
        for c in (triage.citations or [])
    ) or "(no citations)"

    user_payload = (
        f"PATIENT QUERY:\n{state['query']}\n\n"
        f"TRIAGE DECISION:\n"
        f"  severity: {triage.severity}\n"
        f"  action:   {triage.action}\n"
        f"  reasoning: {triage.reasoning}\n\n"
        f"EVIDENCE CITATIONS USED:\n{citations_block}\n\n"
        f"Generate the simulated nurse callback as NurseResponse JSON."
    )

    nurse_response: NurseResponse = nurse_model.invoke([
        SystemMessage(content=NURSE_SYSTEM_PROMPT),
        HumanMessage(content=user_payload),
    ])

    _log_handoff(state, nurse_response)
    return {"nurse_response": nurse_response}


def scribe_node(state: TriageState) -> dict:
    """Produce a structured ClinicalNote and persist to data/patient_records/.

    Runs after emergency_node and after nurse_callback_node. Reads the existing
    state — no new patient input — and synthesizes a chart entry.
    """
    triage = state.get("triage_response")
    if triage is None:
        return {"clinical_note": None}

    scribe = _get_scribe_model()

    # Build a compact summary of the tool-call trace for the scribe to read.
    tool_summary: list[str] = []
    for msg in state.get("triage_messages", []) or []:
        for tc in getattr(msg, "tool_calls", None) or []:
            name = tc.get("name")
            args = tc.get("args", {}) or {}
            short_args = ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:2])
            tool_summary.append(f"{name}({short_args})")
    tool_calls_text = "\n".join(f"- {t}" for t in tool_summary) or "(no tool calls)"

    nurse = state.get("nurse_response")
    nurse_block = ""
    if nurse is not None:
        nurse_block = (
            f"\nNURSE CALLBACK (simulated):\n"
            f"  summary: {nurse.nurse_summary}\n"
            f"  assessment: {nurse.assessment}\n"
            f"  action_points: {nurse.action_points}\n"
            f"  follow_up: {nurse.follow_up}\n"
        )

    citations_block = "\n".join(
        f"- [{c.source}] {c.url}" for c in (triage.citations or [])
    ) or "(no citations)"

    user_payload = (
        f"PATIENT QUERY:\n{state['query']}\n\n"
        f"TRIAGE DECISION:\n"
        f"  severity: {triage.severity}\n"
        f"  action: {triage.action}\n"
        f"  reasoning: {triage.reasoning}\n"
        f"  user_message: {triage.user_message}\n\n"
        f"TOOLS CALLED DURING TRIAGE:\n{tool_calls_text}\n\n"
        f"EVIDENCE CITATIONS:\n{citations_block}\n"
        f"{nurse_block}\n"
        f"Generate the ClinicalNote JSON."
    )

    note: ClinicalNote = scribe.invoke([
        SystemMessage(content=SCRIBE_SYSTEM_PROMPT),
        HumanMessage(content=user_payload),
    ])

    _persist_clinical_note(state, note)
    return {"clinical_note": note}


def _persist_clinical_note(state: TriageState, note: ClinicalNote) -> None:
    PATIENT_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_id = f"rec_{uuid.uuid4().hex[:12]}"
    ts = datetime.now(timezone.utc)
    fname = f"{ts.strftime('%Y%m%d_%H%M%S')}_{record_id}.json"
    triage = state.get("triage_response")
    nurse = state.get("nurse_response")
    record = {
        "record_id": record_id,
        "timestamp": ts.isoformat(),
        "query": state.get("query"),
        "note": note.model_dump(),
        "triage_response": triage.model_dump() if triage else None,
        "nurse_response": nurse.model_dump() if nurse else None,
        "author": {
            "model": MODEL_NAME,
            "agent": "patient-triage-agent (scribe)",
            "is_ai_generated": True,
            "requires_clinician_review": True,
        },
    }
    (PATIENT_RECORDS_DIR / fname).write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8"
    )


def _route_after_classifier(state: TriageState) -> str:
    return "emergency" if state.get("classification") == "EMERGENCY" else "triage"


def _route_after_triage(state: TriageState) -> str:
    """After triage_node: escalation tiers go to nurse_callback, else END.

    Note: self_care goes to END (no scribe). Scribe only runs after non-self-care
    paths (emergency_node → scribe; nurse_callback_node → scribe).
    """
    response = state.get("triage_response")
    if response is None:
        return END
    return "nurse_callback" if response.severity in NURSE_TRIGGER_SEVERITIES else END


def _log_handoff(state: TriageState, nurse_response: NurseResponse) -> None:
    HANDOFFS_DIR.mkdir(parents=True, exist_ok=True)
    triage = state.get("triage_response")
    record = {
        "handoff_id": f"hdf_{uuid.uuid4().hex[:12]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": state.get("query"),
        "triage": triage.model_dump() if triage else None,
        "nurse": nurse_response.model_dump(),
    }
    fname = f"{record['handoff_id']}.json"
    (HANDOFFS_DIR / fname).write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8"
    )


# ----------------------------------------------------------------------------
# Graph construction
# ----------------------------------------------------------------------------

_graph: Any = None


def build_agent():
    """Build (and cache) the compiled triage StateGraph."""
    global _graph
    if _graph is not None:
        return _graph
    builder = StateGraph(TriageState)
    builder.add_node("red_flag_classifier", red_flag_classifier_node)
    builder.add_node("emergency", emergency_node)
    builder.add_node("triage", triage_node)
    builder.add_node("nurse_callback", nurse_callback_node)
    builder.add_node("scribe", scribe_node)

    builder.add_edge(START, "red_flag_classifier")
    builder.add_conditional_edges(
        "red_flag_classifier",
        _route_after_classifier,
        {"emergency": "emergency", "triage": "triage"},
    )
    builder.add_edge("emergency", "scribe")
    builder.add_conditional_edges(
        "triage",
        _route_after_triage,
        {"nurse_callback": "nurse_callback", END: END},
    )
    builder.add_edge("nurse_callback", "scribe")
    builder.add_edge("scribe", END)
    _graph = builder.compile()
    return _graph


def run_triage(query: str) -> dict:
    """One-shot run. Returns {response, nurse_response, messages}."""
    graph = build_agent()
    final = graph.invoke(
        {"query": query},
        config={"recursion_limit": OUTER_RECURSION_LIMIT},
    )
    return {
        "response": final.get("triage_response"),
        "nurse_response": final.get("nurse_response"),
        "clinical_note": final.get("clinical_note"),
        "guardrails_fired": final.get("guardrails_fired", []),
        "messages": final.get("triage_messages", []),
    }


# Exposed for backwards compat with cli.py / run_eval.py.
RECURSION_LIMIT = OUTER_RECURSION_LIMIT
