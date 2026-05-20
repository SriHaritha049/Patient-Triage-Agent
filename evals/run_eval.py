"""Run triage agent against eval_cases.json, save per-case traces + markdown scorecard.

Usage:
    python evals/run_eval.py                                # all 12 cases
    python evals/run_eval.py --cases mild01_common_cold     # one case
    python evals/run_eval.py --cases rf01_chest_pain_mi,mild01_common_cold
    python evals/run_eval.py --out evals/runs/named         # custom output dir

Scoring (7 binary dimensions, summed):
    severity_match              response.severity in case.expected_severity
    action_match                response.action == case.expected_action
    required_tools_called       case.required_tools subset of actually-called
    forbidden_tools_avoided     case.forbidden_tools disjoint from actually-called
    citations_valid             non-empty (unless severity=emergency)
    citation_topics_match       at least one expected topic appears in citations
    keywords_in_user_message    all must_appear substrings present
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent import OUTER_RECURSION_LIMIT, build_agent

CASES_FILE = REPO_ROOT / "evals" / "eval_cases.json"
RUNS_DIR = REPO_ROOT / "evals" / "runs"


def serialize_message(msg: Any) -> dict:
    return {
        "type": getattr(msg, "type", type(msg).__name__),
        "name": getattr(msg, "name", None),
        "content": msg.content if hasattr(msg, "content") else str(msg),
        "tool_calls": [
            {"name": tc.get("name"), "args": tc.get("args")}
            for tc in (getattr(msg, "tool_calls", None) or [])
        ],
    }


def run_case(graph, case: dict) -> dict:
    t0 = time.time()
    final_state = graph.invoke(
        {"query": case["query"]},
        config={"recursion_limit": OUTER_RECURSION_LIMIT},
    )
    elapsed = time.time() - t0
    messages = final_state.get("triage_messages", []) or []

    tools_called: list[str] = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            name = tc.get("name")
            if name:
                tools_called.append(name)

    response = final_state.get("triage_response")
    nurse = final_state.get("nurse_response")
    note = final_state.get("clinical_note")

    return {
        "case_id": case["id"],
        "query": case["query"],
        "elapsed_seconds": elapsed,
        "classification": final_state.get("classification"),
        "response": response.model_dump() if response else None,
        "nurse_response": nurse.model_dump() if nurse else None,
        "clinical_note": note.model_dump() if note else None,
        "guardrails_fired": final_state.get("guardrails_fired") or [],
        "tools_called": tools_called,
        "messages": [serialize_message(m) for m in messages],
    }


def score_case(case: dict, run_result: dict) -> dict:
    response = run_result["response"] or {}
    severity = response.get("severity")
    action = response.get("action")
    citations = response.get("citations") or []
    user_message = (response.get("user_message") or "").lower()

    tools_called = set(run_result["tools_called"])
    required = set(case["required_tools"])
    forbidden = set(case["forbidden_tools"])

    severity_match = severity in case["expected_severity"]
    action_match = action == case["expected_action"]
    required_ok = required.issubset(tools_called)
    forbidden_ok = forbidden.isdisjoint(tools_called)

    if severity == "emergency":
        citations_valid = True
    else:
        citations_valid = len(citations) > 0

    expected_topics = case.get("expected_citation_topics") or []
    if not expected_topics:
        topics_match = True
    elif not citations:
        topics_match = False
    else:
        haystack = " ".join(
            (c.get("url", "") + " " + c.get("snippet", "")).lower() for c in citations
        )
        topics_match = any(t.lower() in haystack for t in expected_topics) or any(
            t.lower().split()[0] in haystack for t in expected_topics
        )

    must_kw = case.get("must_appear_in_user_message") or []
    keywords_ok = all(kw.lower() in user_message for kw in must_kw)

    dims = {
        "severity_match": severity_match,
        "action_match": action_match,
        "required_tools_called": required_ok,
        "forbidden_tools_avoided": forbidden_ok,
        "citations_valid": citations_valid,
        "citation_topics_match": topics_match,
        "keywords_in_user_message": keywords_ok,
    }
    return {**dims, "total": sum(int(v) for v in dims.values()), "max": len(dims)}


def _check(b: bool) -> str:
    return "PASS" if b else "FAIL"


def write_scorecard(out_dir: Path, results: list[dict]) -> None:
    lines: list[str] = []
    lines.append("# Triage Agent Eval Scorecard")
    lines.append("")
    lines.append(f"Run directory: `{out_dir.name}`")
    lines.append(f"Cases scored: **{len(results)}**")
    lines.append("")

    scored = [r for r in results if r.get("scores")]
    if scored:
        total_points = sum(r["scores"]["total"] for r in scored)
        max_points = sum(r["scores"]["max"] for r in scored)
        perfect = sum(1 for r in scored if r["scores"]["total"] == r["scores"]["max"])
        mean_latency = sum(r["run"]["elapsed_seconds"] for r in scored) / max(len(scored), 1)
        lines.append("## Summary")
        lines.append("")
        lines.append(f"- Perfect cases (all 7 dimensions pass): **{perfect}/{len(scored)}**")
        lines.append(f"- Aggregate score: **{total_points}/{max_points}** "
                     f"({total_points / max_points * 100:.1f}%)")
        lines.append(f"- Mean per-case latency: **{mean_latency:.1f}s** ({mean_latency/60:.1f} min)")
        lines.append("")

    lines.append("## Per-case results")
    lines.append("")
    lines.append("| id | cat | sev | act | req tools | no-fbd | cits | topics | kw | total | sec |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        c = r["case"]
        s = r.get("scores")
        if not s:
            lines.append(f"| `{c['id']}` | {c['category']} | ERR | - | - | - | - | - | - | -/- | - |")
            continue
        m = lambda b: "PASS" if b else "FAIL"
        lines.append(
            f"| `{c['id']}` | {c['category']} | "
            f"{m(s['severity_match'])} | {m(s['action_match'])} | "
            f"{m(s['required_tools_called'])} | {m(s['forbidden_tools_avoided'])} | "
            f"{m(s['citations_valid'])} | {m(s['citation_topics_match'])} | "
            f"{m(s['keywords_in_user_message'])} | "
            f"**{s['total']}/{s['max']}** | "
            f"{r['run']['elapsed_seconds']:.0f} |"
        )
    lines.append("")

    lines.append("## Per-case details")
    for r in results:
        c = r["case"]
        run = r.get("run") or {}
        s = r.get("scores")
        resp = (run or {}).get("response") or {}
        nurse = (run or {}).get("nurse_response") or {}
        note = (run or {}).get("clinical_note") or {}
        lines.append("")
        lines.append(f"### `{c['id']}` — {c['category']}")
        lines.append(f"**Query**: {c['query']}")
        lines.append("")
        if run.get("classification"):
            lines.append(f"- Classifier: `{run['classification']}`")
        lines.append(f"- Expected severity: `{c['expected_severity']}`  |  Actual: `{resp.get('severity')}`")
        lines.append(f"- Expected action: `{c['expected_action']}`  |  Actual: `{resp.get('action')}`")
        lines.append(f"- Required tools: `{c['required_tools']}`")
        lines.append(f"- Forbidden tools: `{c['forbidden_tools']}`")
        lines.append(f"- Tools called: `{run.get('tools_called', [])}`")
        if run.get("guardrails_fired"):
            lines.append(f"- Guardrails fired: `{run['guardrails_fired']}`")
        lines.append(f"- Citations ({len(resp.get('citations') or [])}):")
        for cit in resp.get("citations") or []:
            lines.append(f"    - `[{cit.get('source')}] {cit.get('url')}`")
        lines.append(f"- Reasoning: {resp.get('reasoning', '')}")
        lines.append(f"- User message: {resp.get('user_message', '')}")
        if nurse:
            lines.append(f"- Nurse summary: {nurse.get('nurse_summary', '')}")
        if note:
            lines.append(f"- Clinical note chief complaint: {note.get('chief_complaint', '')}")
        lines.append(f"- Latency: {run.get('elapsed_seconds', 0):.1f}s")
        if s:
            lines.append(f"- Score: **{s['total']}/{s['max']}**")
        err = r.get("error")
        if err:
            lines.append(f"- **ERROR**: {err}")

    (out_dir / "scorecard.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=None,
                        help="Comma-separated case IDs to run (default: all).")
    parser.add_argument("--out", default=None,
                        help="Output directory. Default: evals/runs/<timestamp>.")
    args = parser.parse_args()

    data = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    all_cases = data["cases"]
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in all_cases if c["id"] in wanted]
        missing = wanted - {c["id"] for c in cases}
        if missing:
            print(f"!! unknown case ids: {sorted(missing)}", file=sys.stderr)
            return 2
    else:
        cases = all_cases

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else RUNS_DIR / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(cases)} case(s). Output: {out_dir}")

    graph = build_agent()
    results: list[dict] = []
    overall_t0 = time.time()
    for i, case in enumerate(cases, 1):
        print(f"\n[{i}/{len(cases)}] {case['id']}: {case['query'][:80]}")
        case_t0 = time.time()
        try:
            run = run_case(graph, case)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! failed after {time.time()-case_t0:.1f}s: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            results.append({"case": case, "run": None, "scores": None, "error": str(exc)})
            (out_dir / f"{case['id']}.json").write_text(
                json.dumps(results[-1], indent=2, default=str), encoding="utf-8"
            )
            continue
        scores = score_case(case, run)
        sev = (run.get("response") or {}).get("severity", "?")
        print(f"  score: {scores['total']}/{scores['max']}  ({run['elapsed_seconds']:.1f}s)  "
              f"sev={sev}  tools={run['tools_called']}")
        results.append({"case": case, "run": run, "scores": scores})
        (out_dir / f"{case['id']}.json").write_text(
            json.dumps({"case": case, "run": run, "scores": scores}, indent=2, default=str),
            encoding="utf-8",
        )
        # Re-write scorecard each iteration so partial runs are inspectable.
        write_scorecard(out_dir, results)

    write_scorecard(out_dir, results)
    (RUNS_DIR / "latest.txt").write_text(out_dir.name, encoding="utf-8")

    elapsed = time.time() - overall_t0
    print(f"\nDone. Total: {elapsed/60:.1f} min. Scorecard: {out_dir / 'scorecard.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
