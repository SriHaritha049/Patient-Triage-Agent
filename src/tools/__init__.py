"""LangChain @tool functions exposed to the triage agent."""

from tools.kb_search import kb_search
from tools.openfda import openfda_adverse_events, openfda_recalls
from tools.escalate import escalate_to_nurse
from tools.emergency import route_to_emergency

ALL_TOOLS = [
    kb_search,
    openfda_adverse_events,
    openfda_recalls,
    escalate_to_nurse,
    route_to_emergency,
]
