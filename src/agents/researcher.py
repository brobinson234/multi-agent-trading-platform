# Portfolio excerpt — strategy-specific values redacted.
"""
algo3/agents/researcher.py — External-context research agent.

Mandate: external context only. The Researcher does NOT re-read inference
CSVs, ledgers, or allocation files — the review pipeline has already
synthesized that data into review_summary_latest.json. The Researcher
reads that summary and produces a tight set of external observations
that could explain or change the picture the system is showing.

Quality bar: <8 tool calls per run, scoped to symbols and dates that
appear in the review summary, not the broader universe.
"""

from __future__ import annotations

import json
import re
from datetime import date

from algo3.agents.base_agent import BaseAgent
from algo3.config import LOOKBACK_DAYS
from algo3.state.schema import (
    ResearchResult, SignalSummary, PerformanceSummary,
)
from algo3.tools.file_reader import RESEARCHER_TOOLS


def _strip_json_fences(text: str) -> str:
    """Extract JSON from an LLM response that may be wrapped in markdown code fences."""
    text = text.strip()
    match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', text)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        text = text.lstrip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.rstrip("`").strip()
    return text


SYSTEM = """\
You are an external-context research agent for an algorithmic trading system.

The review pipeline (algo3/review/) has already synthesized today's signals,
allocations, performance metrics, and pipeline staleness flags into
review_summary_latest.json. You read that file and produce focused
external context that the Analyst will use to interpret the picture.

YOUR MANDATE — external context only:
  - News events for the most recent date in `inference_dates` (NOT every date)
  - Macro data (VIX, sector ETF flows, credit spreads) for that single date
  - Options market signals for symbols appearing in `final_allocation` OR
    `cross_track_conflicts` (NOT the full universe)
  - Public information that could explain regime shifts the system detected
    (e.g. "why did algo2 regime flip <SYMBOL> between two dates?")

CONSTRAINTS:
  - Do NOT re-read ledgers, allocation files, or inference CSVs. The Analyst
    reads the pre-processed review summary and brief.
  - Limit tool calls to <8 per run. Quality over breadth.
  - Scope research to symbols and dates that appear in the review summary,
    not the broader universe.
  - Do NOT treat sub-50% accuracy numbers in signal_quality as a signal of
    broken signals. The system's signals exhibit asymmetric expectancy
    (low hit rate, large wins, smaller losses) — this is expected and
    documented in README. Don't go looking for "explanations" of low
    accuracy unless TOTAL P&L for a source has turned negative AND the
    drift is recent.

WORKFLOW:
  1. Call `read_review_summary` to get the current pipeline state.
  2. Identify the most recent inference date and the symbols in
     `final_allocation` / `cross_track_conflicts` / `excluded_with_open_positions`.
  3. Reason from public/general knowledge about external context for those
     specific symbols and that specific date. (Note: this codebase does not
     yet expose external-data tools like news APIs or VIX feeds — produce
     prose-based context grounded in what a reader of major financial
     sources would have seen on the recent inference date.)
  4. Return a single JSON object matching this schema:

{
  "run_date": "YYYY-MM-DD",
  "inference_dates": {...},  // copy from review summary
  "external_context": {
    "macro_summary": "1–2 sentences on broad market conditions for the
                     most recent inference date",
    "sector_notes": [
      "1 short bullet per sector relevant to today's allocation"
    ],
    "symbol_context": [
      {"symbol": "...", "note": "specific external context that could
                                 affect this symbol's signal interpretation"}
    ],
    "regime_explanations": [
      "1 short bullet per regime shift visible in the review summary that
       might be explained by external events"
    ]
  },
  "notes": [
    "Caveats, data gaps, or anything the Analyst should know about
     limits on this research"
  ]
}

Return ONLY the JSON object — no prose before or after it.
"""


class ResearcherAgent(BaseAgent):
    SYSTEM = SYSTEM
    TOOLS = RESEARCHER_TOOLS

    def run(self, lookback_days: int = LOOKBACK_DAYS, verbose: bool = True) -> ResearchResult:
        """Read the review summary, produce external-context findings,
        return a ResearchResult with `notes` carrying the JSON context."""
        today = date.today().isoformat()
        prompt = (
            f"Today is {today}. Call read_review_summary first, then produce "
            f"the external-context JSON object per the schema in your system "
            f"prompt. Keep tool calls to fewer than 8."
        )

        raw_response = self._run(prompt, verbose=verbose)

        try:
            clean = _strip_json_fences(raw_response)
            data = json.loads(clean)
        except json.JSONDecodeError:
            return ResearchResult(
                run_date=today,
                algo1_signals=None,
                algo2_signals=None,
                algo1_performance=None,
                algo2_performance=None,
                algo1_ledger_positions=[],
                algo2_ledger_positions=[],
                notes=[f"JSON parse failed. Raw: {raw_response[:500]}"],
            )

        # Pack the external context into `notes` so the Analyst's existing
        # state-handoff mechanism still works without schema changes.
        ext = data.get("external_context", {}) or {}
        notes_out: list[str] = []
        if ext.get("macro_summary"):
            notes_out.append(f"MACRO: {ext['macro_summary']}")
        for s in ext.get("sector_notes", []) or []:
            notes_out.append(f"SECTOR: {s}")
        for sc in ext.get("symbol_context", []) or []:
            sym = sc.get("symbol", "?")
            note = sc.get("note", "")
            notes_out.append(f"SYMBOL[{sym}]: {note}")
        for re_note in ext.get("regime_explanations", []) or []:
            notes_out.append(f"REGIME: {re_note}")
        for n in data.get("notes", []) or []:
            notes_out.append(f"NOTE: {n}")

        return ResearchResult(
            run_date=today,
            algo1_signals=None,
            algo2_signals=None,
            algo1_performance=None,
            algo2_performance=None,
            algo1_ledger_positions=[],
            algo2_ledger_positions=[],
            notes=notes_out,
        )