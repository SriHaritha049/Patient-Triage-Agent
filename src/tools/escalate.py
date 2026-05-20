"""escalate_to_nurse: mocked escalation that appends a JSONL record."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ESCALATION_LOG = REPO_ROOT / "data" / "escalations.jsonl"

Urgency = Literal["routine_nurse", "same_day_nurse", "urgent"]


@tool
def escalate_to_nurse(
    patient_summary: str,
    urgency: Urgency,
    symptoms: list[str],
    reasoning: str,
) -> str:
    """Escalate the patient to a nurse for follow-up. Use this for any non-emergency routing tier that requires human review.

    Use this when severity is `routine_nurse`, `same_day_nurse`, or `urgent`. Do NOT
    use for self-care (no human needed) or emergency (use `route_to_emergency`).

    Args:
        patient_summary: 1-2 sentence summary of the patient's situation in plain
            language a nurse can act on. Include key symptoms and timeline.
        urgency: One of "routine_nurse" (within a few days), "same_day_nurse" (today),
            or "urgent" (within hours, urgent care).
        symptoms: Short list of the patient's reported symptoms as concise phrases
            (e.g., ["fever 102F x3 days", "new rash on trunk"]).
        reasoning: 1-2 sentences explaining why this tier was chosen.

    Returns:
        A confirmation string including the escalation record id.
    """
    record_id = f"esc_{uuid.uuid4().hex[:12]}"
    record = {
        "id": record_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": "nurse_escalation",
        "urgency": urgency,
        "patient_summary": patient_summary,
        "symptoms": symptoms,
        "reasoning": reasoning,
    }
    ESCALATION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ESCALATION_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return f"Escalated to nurse ({urgency}). Record id: {record_id}."
