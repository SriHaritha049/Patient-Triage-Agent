"""route_to_emergency: mocked emergency routing that appends a JSONL record."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import tool

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EMERGENCY_LOG = REPO_ROOT / "data" / "emergencies.jsonl"


@tool
def route_to_emergency(
    patient_summary: str,
    reason: str,
    red_flags: list[str],
) -> str:
    """Route the patient to emergency services (911 / ER). Use ONLY for life-threatening or red-flag presentations.

    Trigger immediately, BEFORE running `kb_search`, when the patient's message
    matches any red-flag pattern from your instructions (chest pain with radiation,
    fever + stiff neck, stroke FAST signs, anaphylaxis, suicidal intent, severe
    bleeding, loss of consciousness, severe burns, severe breathing difficulty).

    Args:
        patient_summary: 1-2 sentence summary the emergency dispatcher can act on.
            Include observable symptoms, time course, and any known conditions.
        reason: Short reason for emergency routing (e.g., "chest pain radiating to
            left arm with diaphoresis — possible MI").
        red_flags: The specific red-flag patterns matched, as short phrases (e.g.,
            ["chest pain radiating to arm", "shortness of breath"]).

    Returns:
        A confirmation string including the emergency record id.
    """
    record_id = f"emg_{uuid.uuid4().hex[:12]}"
    record = {
        "id": record_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "kind": "emergency_routing",
        "patient_summary": patient_summary,
        "reason": reason,
        "red_flags": red_flags,
    }
    EMERGENCY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with EMERGENCY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return f"Emergency routing initiated. Record id: {record_id}. Patient should call 911 or go to ER now."
