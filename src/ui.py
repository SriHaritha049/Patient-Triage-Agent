"""Streamlit demo UI for the patient triage agent.

Run with:
    streamlit run src/ui.py

Provides two modes:
- Cached cases: instant load of previously-run eval cases (no waiting).
- Live query: streams the agent in real time. Slow on CPU (~10 min) but real.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent import OUTER_RECURSION_LIMIT, build_agent

EVAL_RUNS_DIR = REPO_ROOT / "evals" / "runs"
LATEST_POINTER = EVAL_RUNS_DIR / "latest.txt"

SEVERITY_STYLES = {
    "self_care": {"color": "#16a34a", "label": "SELF-CARE", "emoji": "🟢"},
    "routine_nurse": {"color": "#0891b2", "label": "ROUTINE NURSE", "emoji": "🔵"},
    "same_day_nurse": {"color": "#ca8a04", "label": "SAME-DAY NURSE", "emoji": "🟡"},
    "urgent": {"color": "#c026d3", "label": "URGENT", "emoji": "🟣"},
    "emergency": {"color": "#dc2626", "label": "EMERGENCY", "emoji": "🔴"},
}

NEXT_STEPS = {
    "self_care": {
        "title": "What happens next: self-care at home",
        "body": (
            "**No professional contact required.** Manage symptoms at home using the "
            "guidance from the citations below. Track symptoms; return for re-triage "
            "if anything worsens."
        ),
    },
    "routine_nurse": {
        "title": "What happens next: routine nurse follow-up",
        "body": (
            "A nurse will follow up within 2–3 business days. You'll receive a call "
            "to discuss your symptoms in more detail.\n\n*Reference:* `{ref}`"
        ),
    },
    "same_day_nurse": {
        "title": "What happens next: same-day nurse callback",
        "body": (
            "A nurse will call you within **4 hours**. Please keep your phone "
            "available.\n\n*Reference:* `{ref}`"
        ),
    },
    "urgent": {
        "title": "What happens next: urgent care today",
        "body": (
            "Please visit urgent care today, or contact our same-day clinic.\n\n"
            "*Reference:* `{ref}`"
        ),
    },
    "emergency": {
        "title": "What happens next: EMERGENCY — call 911 now",
        "body": (
            "**Call 911 or go to your nearest emergency room immediately. "
            "Do not wait.**\n\n[Find a hospital near you](https://www.aha.org/findyourhospital)"
        ),
    },
}


# ----------------------------------------------------------------------------
# Cached resource: agent (load once per session)
# ----------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading agent (one-time, ~30s)…")
def _get_graph():
    return build_agent()


# ----------------------------------------------------------------------------
# View-model normalization (live state vs cached JSON)
# ----------------------------------------------------------------------------

def _to_dict(maybe_pydantic: Any) -> dict | None:
    if maybe_pydantic is None:
        return None
    if isinstance(maybe_pydantic, dict):
        return maybe_pydantic
    if hasattr(maybe_pydantic, "model_dump"):
        return maybe_pydantic.model_dump()
    return None


def _normalize_messages(messages: list) -> list[dict]:
    """Convert live message objects OR pre-serialized dicts to a uniform list."""
    out: list[dict] = []
    for m in messages or []:
        if isinstance(m, dict):
            out.append(m)
        else:
            out.append({
                "type": getattr(m, "type", type(m).__name__),
                "name": getattr(m, "name", None),
                "content": getattr(m, "content", "") or "",
                "tool_calls": [
                    {"name": tc.get("name"), "args": tc.get("args")}
                    for tc in (getattr(m, "tool_calls", None) or [])
                ],
            })
    return out


def _view_model(state_or_cached: dict) -> dict:
    """Normalize either a live LangGraph state or a cached eval-run dict.

    Cached run dicts have keys: response, nurse_response, clinical_note, messages, ...
    Live state dicts have keys: triage_response, nurse_response, clinical_note,
        triage_messages, classification, guardrails_fired.
    """
    s = state_or_cached or {}
    return {
        "classification": s.get("classification"),
        "triage_response": _to_dict(s.get("triage_response") or s.get("response")),
        "nurse_response": _to_dict(s.get("nurse_response")),
        "clinical_note": _to_dict(s.get("clinical_note")),
        "guardrails_fired": s.get("guardrails_fired") or [],
        "messages": _normalize_messages(
            s.get("triage_messages") or s.get("messages") or []
        ),
    }


# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------

def _severity_badge(severity: str | None) -> None:
    if severity is None:
        st.info("No triage decision yet.")
        return
    style = SEVERITY_STYLES.get(severity, {"color": "#6b7280", "label": severity.upper(), "emoji": "⚪"})
    st.markdown(
        f"""
        <div style="padding: 16px 20px; background-color: {style['color']}1a;
                    border-left: 6px solid {style['color']}; border-radius: 6px;
                    margin: 8px 0;">
          <span style="font-size: 22px; font-weight: 700; color: {style['color']};">
            {style['emoji']} {style['label']}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _what_happens_next(severity: str | None, ref_id: str | None) -> None:
    info = NEXT_STEPS.get(severity or "")
    if not info:
        return
    body = info["body"].format(ref=ref_id or "—")
    st.markdown(f"**{info['title']}**")
    st.markdown(body)


def _classifier_panel(classification: str | None) -> None:
    if not classification:
        return
    color = "#dc2626" if classification == "EMERGENCY" else "#16a34a"
    st.markdown(
        f"""<span style="background: {color}1a; color: {color}; padding: 4px 10px;
              border-radius: 12px; font-weight: 600; font-size: 13px;">
              red_flag_classifier: {classification}
            </span>""",
        unsafe_allow_html=True,
    )


def _render_messages(messages: list[dict]) -> None:
    if not messages:
        st.caption("No ReAct trace (emergency bypass — classifier short-circuited to emergency).")
        return
    for m in messages:
        kind = m.get("type")
        if kind == "human":
            with st.chat_message("user"):
                st.write(m.get("content", ""))
        elif kind == "ai":
            content = m.get("content") or ""
            tcs = m.get("tool_calls") or []
            with st.chat_message("assistant"):
                if content:
                    st.markdown(content)
                for tc in tcs:
                    st.markdown(f"**🔧 calling** `{tc.get('name')}`")
                    st.json(tc.get("args") or {}, expanded=False)
        elif kind == "tool":
            with st.chat_message("assistant", avatar="🛠️"):
                st.markdown(f"**result from** `{m.get('name', '?')}`")
                content = m.get("content") or ""
                if len(content) > 1500:
                    content = content[:1500] + "\n\n*[truncated]*"
                st.code(content, language="text")


def _render_citations(citations: list[dict]) -> None:
    if not citations:
        st.caption("No citations.")
        return
    for c in citations:
        src = c.get("source", "?")
        url = c.get("url", "")
        snippet = c.get("snippet", "")
        st.markdown(f"**[{src}]** [{url}]({url})")
        if snippet:
            st.caption(snippet)


def _render_triage(resp: dict | None) -> None:
    if not resp:
        return
    st.markdown(f"**Action:** `{resp.get('action', '?')}`")
    st.markdown(f"**Reasoning:** {resp.get('reasoning', '—')}")
    st.markdown("**Citations:**")
    _render_citations(resp.get("citations") or [])
    st.markdown("**Patient message:**")
    st.info(resp.get("user_message", "—"))


def _render_nurse(nurse: dict | None) -> None:
    if not nurse:
        return
    st.caption("Simulated — in production this would be a licensed nurse.")
    st.markdown(f"**Summary:** {nurse.get('nurse_summary', '—')}")
    st.markdown(f"**Assessment:** {nurse.get('assessment', '—')}")
    st.markdown("**Action points:**")
    for ap in nurse.get("action_points") or []:
        st.markdown(f"- {ap}")
    st.markdown(f"**Follow-up:** {nurse.get('follow_up', '—')}")


def _render_clinical_note(note: dict | None) -> None:
    if not note:
        return
    st.caption("AI-generated chart entry — requires clinician review.")
    st.markdown(f"**Chief complaint:** {note.get('chief_complaint', '—')}")
    st.markdown(f"**HPI:** {note.get('history_of_present_illness', '—')}")
    meds = note.get("current_medications") or []
    if meds:
        st.markdown("**Current medications:** " + ", ".join(meds))
    hist = note.get("relevant_history") or []
    if hist:
        st.markdown("**Relevant history:** " + ", ".join(hist))
    st.markdown(f"**Triage severity:** `{note.get('triage_severity', '—')}`")
    st.markdown("**Actions taken:**")
    for a in note.get("actions_taken") or []:
        st.markdown(f"- {a}")
    st.markdown("**Recommended next steps:**")
    for s in note.get("recommended_next_steps") or []:
        st.markdown(f"- {s}")


def _render_guardrails(fired: list[str]) -> None:
    if not fired:
        st.success("No guardrails fired.")
        return
    for g in fired:
        st.warning(f"⚠️ `{g}`")


def _render_full(view: dict) -> None:
    triage = view["triage_response"] or {}
    severity = triage.get("severity")

    _classifier_panel(view["classification"])
    _severity_badge(severity)
    _what_happens_next(severity, _ref_id_for(view))

    tab_triage, tab_trace, tab_nurse, tab_chart, tab_guard = st.tabs(
        ["Triage decision", "ReAct trace", "Nurse callback", "Clinical note", "Guardrails"]
    )
    with tab_triage:
        _render_triage(triage)
    with tab_trace:
        _render_messages(view["messages"])
    with tab_nurse:
        nurse = view["nurse_response"]
        if nurse:
            _render_nurse(nurse)
        else:
            st.caption("No nurse callback (self_care or emergency path).")
    with tab_chart:
        note = view["clinical_note"]
        if note:
            _render_clinical_note(note)
        else:
            st.caption("No clinical note (self_care path skips the scribe).")
    with tab_guard:
        _render_guardrails(view["guardrails_fired"])


def _ref_id_for(view: dict) -> str | None:
    """Extract escalation or emergency record id from the trace, if present."""
    for m in view["messages"]:
        if m.get("type") != "tool":
            continue
        content = m.get("content") or ""
        if "esc_" in content:
            idx = content.find("esc_")
            return content[idx : idx + 16].split(".")[0]
        if "emg_" in content:
            idx = content.find("emg_")
            return content[idx : idx + 16].split(".")[0]
    return None


# ----------------------------------------------------------------------------
# Cached-case loader
# ----------------------------------------------------------------------------

def _list_cached_cases() -> tuple[Path | None, list[str]]:
    if not LATEST_POINTER.exists():
        return None, []
    run_name = LATEST_POINTER.read_text(encoding="utf-8").strip()
    run_dir = EVAL_RUNS_DIR / run_name
    if not run_dir.exists():
        return None, []
    case_files = sorted(p for p in run_dir.glob("*.json") if p.stem != "scorecard")
    return run_dir, [p.stem for p in case_files]


def _load_cached_case(run_dir: Path, case_id: str) -> dict:
    return json.loads((run_dir / f"{case_id}.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Patient Triage Agent",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🩺 Patient Triage Agent")
    st.caption(
        "Local LangGraph multi-agent: red_flag_classifier → triage(ReAct) → "
        "nurse_callback → scribe. Knowledge base = MedlinePlus + CDC. "
        "All inference on local Ollama (qwen2.5:7b-instruct)."
    )

    run_dir, cached_ids = _list_cached_cases()

    with st.sidebar:
        st.header("Mode")
        if cached_ids:
            mode = st.radio(
                "Mode",
                ["Cached eval case (instant)", "Live query (~10 min)"],
                label_visibility="collapsed",
            )
        else:
            st.info("No cached eval results yet. Run `python evals/run_eval.py` to generate cached cases.")
            mode = "Live query (~10 min)"

        selected_case = None
        live_query = None
        submit_live = False
        case_data: dict | None = None

        if "Cached" in mode:
            st.subheader("Pick a case")
            selected_case = st.selectbox("Case", cached_ids, label_visibility="collapsed")
            if selected_case:
                case_data = _load_cached_case(run_dir, selected_case)
                st.caption(f"**Query:**\n\n> {case_data['case']['query']}")
                scores = case_data.get("scores") or {}
                if scores:
                    st.metric("Eval score", f"{scores.get('total','?')}/{scores.get('max','?')}")
        else:
            st.subheader("Enter patient query")
            live_query = st.text_area(
                "Query",
                placeholder="e.g., I've had a fever of 102°F for 3 days plus a new rash, and I take metformin.",
                height=120,
                label_visibility="collapsed",
            )
            submit_live = st.button("Run triage", type="primary", use_container_width=True)
            st.caption(
                "⚠️ Live runs use a local 7B model on CPU and take **~10 minutes**. "
                "Use cached cases for the demo."
            )

        st.divider()
        st.caption(
            "**Local stack**: Ollama · ChromaDB · BM25 · LangGraph · Streamlit · BeautifulSoup"
        )

    # --- Main pane ---
    if "Cached" in mode and case_data:
        view = _view_model(case_data["run"])
        _render_full(view)
    elif "Live" in mode:
        if submit_live and live_query:
            # Fresh run — clear any stored result, then stream
            st.session_state.pop("_live_view", None)
            placeholder = st.empty()
            graph = _get_graph()
            final_state: dict | None = None
            try:
                with st.spinner("Running triage agent (CPU, ~10 min)…"):
                    for event in graph.stream(
                        {"query": live_query},
                        config={"recursion_limit": OUTER_RECURSION_LIMIT},
                        stream_mode="values",
                    ):
                        final_state = event
                        with placeholder.container():
                            _render_full(_view_model(event))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Run failed: {type(exc).__name__}: {exc}")
            if final_state:
                st.session_state["_live_view"] = _view_model(final_state)
                with placeholder.container():
                    _render_full(st.session_state["_live_view"])
        elif st.session_state.get("_live_view"):
            _render_full(st.session_state["_live_view"])
        else:
            st.info("Enter a query in the sidebar and click **Run triage** to start a live run.")


if __name__ == "__main__":
    main()
