"""CLI entry point: streams the ReAct trace, then prints the final TriageResponse."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from rich.console import Console
from rich.json import JSON
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from agent import RECURSION_LIMIT, apply_citation_safety_net, build_agent

console = Console()


def _msg_kind(message: Any) -> str:
    return getattr(message, "type", type(message).__name__)


def _render_ai_message(msg: Any) -> None:
    content = msg.content or ""
    tool_calls = getattr(msg, "tool_calls", None) or []
    if content:
        console.print(Panel(content, title="agent: thought / response",
                            border_style="cyan", expand=False))
    for tc in tool_calls:
        name = tc.get("name", "?")
        args = tc.get("args", {})
        console.print(Panel(JSON.from_data(args), title=f"agent: tool call -> {name}",
                            border_style="yellow", expand=False))


def _render_tool_message(msg: Any) -> None:
    name = getattr(msg, "name", "?")
    content = msg.content or ""
    if len(content) > 1200:
        content = content[:1200].rstrip() + "\n... [truncated]"
    console.print(Panel(content, title=f"tool result <- {name}",
                        border_style="green", expand=False))


def _render_human_message(msg: Any) -> None:
    console.print(Panel(msg.content or "", title="user", border_style="blue", expand=False))


def _render_message(msg: Any) -> None:
    kind = _msg_kind(msg)
    if kind == "ai":
        _render_ai_message(msg)
    elif kind == "tool":
        _render_tool_message(msg)
    elif kind == "human":
        _render_human_message(msg)


def _render_clinical_note(note) -> None:
    body = Text()
    body.append("(AI-generated chart entry — requires clinician review)\n\n",
                style="italic dim")
    body.append("chief_complaint:\n", style="bold")
    body.append(f"  {note.chief_complaint}\n\n")
    body.append("history_of_present_illness:\n", style="bold")
    body.append(f"  {note.history_of_present_illness}\n\n")
    body.append("current_medications:\n", style="bold")
    if note.current_medications:
        for m in note.current_medications:
            body.append(f"  • {m}\n")
    else:
        body.append("  (none mentioned)\n", style="dim")
    body.append("\nrelevant_history:\n", style="bold")
    if note.relevant_history:
        for h in note.relevant_history:
            body.append(f"  • {h}\n")
    else:
        body.append("  (none mentioned)\n", style="dim")
    body.append(f"\ntriage_severity: ", style="bold")
    body.append(f"{note.triage_severity}\n\n")
    body.append("actions_taken:\n", style="bold")
    for a in note.actions_taken:
        body.append(f"  • {a}\n")
    body.append("\nrecommended_next_steps:\n", style="bold")
    for s in note.recommended_next_steps:
        body.append(f"  • {s}\n")
    console.print(Panel(body, title="CLINICAL NOTE (scribe)",
                        border_style="magenta", expand=False))


def _render_guardrails(fired: list) -> None:
    if not fired:
        return
    body = Text()
    body.append("guardrails fired during this run:\n", style="bold")
    for g in fired:
        body.append(f"  • {g}\n", style="yellow")
    console.print(Panel(body, title="GUARDRAILS", border_style="yellow", expand=False))


def _render_nurse(nurse) -> None:
    body = Text()
    body.append("(SIMULATED — in production this would be a licensed nurse)\n\n",
                style="italic dim")
    body.append("nurse_summary:\n", style="bold")
    body.append(f"  {nurse.nurse_summary}\n\n")
    body.append("assessment:\n", style="bold")
    body.append(f"  {nurse.assessment}\n\n")
    body.append("action_points:\n", style="bold")
    for ap in nurse.action_points:
        body.append(f"  • {ap}\n")
    body.append("\nfollow_up:\n", style="bold")
    body.append(f"  {nurse.follow_up}")
    console.print(Panel(body, title="NURSE CALLBACK (post-escalation)",
                        border_style="cyan", expand=False))


def _render_response(response) -> None:
    if response is None:
        console.print(Panel("No structured response returned.",
                            title="FINAL RESPONSE", border_style="red"))
        return
    sev = response.severity
    sev_color = {
        "self_care": "green",
        "routine_nurse": "cyan",
        "same_day_nurse": "yellow",
        "urgent": "magenta",
        "emergency": "red",
    }.get(sev, "white")
    body = Text()
    body.append(f"severity:  ", style="bold")
    body.append(f"{sev}\n", style=f"bold {sev_color}")
    body.append(f"action:    ", style="bold")
    body.append(f"{response.action}\n")
    body.append(f"reasoning: ", style="bold")
    body.append(f"{response.reasoning}\n\n")
    body.append("citations:\n", style="bold")
    if not response.citations:
        body.append("  (none)\n", style="dim")
    else:
        for c in response.citations:
            body.append(f"  [{c.source}] {c.url}\n", style="dim")
            body.append(f"    {c.snippet}\n", style="dim italic")
    body.append("\nuser_message:\n", style="bold")
    body.append(response.user_message)
    console.print(Panel(body, title="FINAL TRIAGE RESPONSE",
                        border_style=sev_color, expand=False))


def run(query: str) -> int:
    agent = build_agent()
    console.print(Rule(f"[bold]Query[/bold]: {query}"))
    seen_ids: set[str] = set()
    final_state: dict | None = None

    classifier_shown = False
    for event in agent.stream(
        {"query": query},
        config={"recursion_limit": RECURSION_LIMIT},
        stream_mode="values",
    ):
        final_state = event
        cls = event.get("classification")
        if cls and not classifier_shown:
            color = "red" if cls == "EMERGENCY" else "green"
            console.print(Panel(
                f"classification: [bold {color}]{cls}[/bold {color}]\n"
                f"(EMERGENCY -> bypass to emergency node; PROCEED -> full triage)",
                title="red_flag_classifier",
                border_style=color,
                expand=False,
            ))
            classifier_shown = True
        for msg in event.get("triage_messages", []):
            mid = getattr(msg, "id", None) or id(msg)
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            _render_message(msg)

    console.print(Rule("[bold]Done[/bold]"))
    if final_state is None:
        console.print("[red]Agent produced no output.[/red]")
        return 1
    response = final_state.get("triage_response")
    if response is not None:
        response = apply_citation_safety_net(
            response, final_state.get("triage_messages", [])
        )
    _render_response(response)
    _render_guardrails(final_state.get("guardrails_fired") or [])
    nurse = final_state.get("nurse_response")
    if nurse is not None:
        _render_nurse(nurse)
    note = final_state.get("clinical_note")
    if note is not None:
        _render_clinical_note(note)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="The patient's free-text query.")
    args = parser.parse_args()
    return run(args.query)


if __name__ == "__main__":
    sys.exit(main())
