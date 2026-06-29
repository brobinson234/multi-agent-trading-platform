# Portfolio excerpt — strategy-specific values redacted.
"""
algo3/orchestrator.py — Pipeline coordinator.

Runs the full Researcher → Analyst pipeline in sequence, wires the outputs
together, persists the AnalysisResult to disk, and returns the final
OrchestratorState.

Usage (programmatic):
    from algo3.orchestrator import run_pipeline
    state = run_pipeline()

Usage (as a scheduled task):
    See main.py — it calls run_pipeline() and prints/logs the result.
"""

from __future__ import annotations

import time
import traceback
from datetime import date

from algo3.agents.researcher import ResearcherAgent
from algo3.agents.analyst import AnalystAgent
from algo3.memory.context_store import save_analysis, build_history_context
from algo3.state.schema import OrchestratorState
from algo3.config import LOOKBACK_DAYS


def run_pipeline(
    lookback_days: int = LOOKBACK_DAYS,
    verbose: bool = True,
    inject_history: bool = True,
) -> OrchestratorState:
    """
    Execute the full algo3 research-and-analysis pipeline.

    Steps:
      1. ResearcherAgent gathers data from algo1 + algo2.
      2. (Optional) Load recent prior analyses for continuity.
      3. AnalystAgent interprets the research + history.
      4. Persist the AnalysisResult to algo3/logs/.
      5. Return the completed OrchestratorState.

    Parameters
    ----------
    lookback_days:
        How many calendar days of inference files / performance data to consider.
    verbose:
        Stream Claude's thinking and tool calls to stdout.
    inject_history:
        Whether to prepend recent saved analyses to the Analyst's context.
        Useful for continuity; set False to get a cold-start analysis.
    """
    state = OrchestratorState(run_date=date.today().isoformat())

    # ── Step 1: Research ──────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("STEP 1 — ResearcherAgent: gathering data …")
        print("=" * 60)

    try:
        researcher = ResearcherAgent()
        state.research = researcher.run(lookback_days=lookback_days, verbose=verbose)
    except Exception as exc:
        msg = f"ResearcherAgent failed: {exc}\n{traceback.format_exc()}"
        state.errors.append(msg)
        if verbose:
            print(f"\n[ERROR] {msg}")
        return state

    if verbose:
        _print_research_summary(state.research)

    # ── Rate-limit buffer ─────────────────────────────────────────────────────
    # Lower-tier accounts cap tokens/min. Pause to let the window reset
    # before firing the Analyst immediately after the Researcher.
    if verbose:
        print("\n[waiting 65s for rate-limit window to reset …]")
    time.sleep(65)

    # ── Step 2: Analyst ───────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("STEP 2 — AnalystAgent: generating insights …")
        print("=" * 60)

    try:
        analyst = AnalystAgent()

        # Optionally augment the system context with recent history
        if inject_history:
            history_block = build_history_context(days=3)
            if verbose and history_block != "No prior analysis history available.":
                print(f"\n[context] Injecting {len(history_block)} chars of prior history\n")
            # Temporarily patch the system prompt with history appended
            original_system = analyst.SYSTEM
            analyst.SYSTEM = original_system + "\n\n" + history_block

        state.analysis = analyst.run(research=state.research, verbose=verbose)

        if inject_history:
            analyst.SYSTEM = original_system  # restore

    except Exception as exc:
        msg = f"AnalystAgent failed: {exc}\n{traceback.format_exc()}"
        state.errors.append(msg)
        if verbose:
            print(f"\n[ERROR] {msg}")
        return state

    # ── Step 3: Persist ───────────────────────────────────────────────────────
    try:
        saved_path = save_analysis(state.analysis)
        if verbose:
            print(f"\n[saved] Analysis written to {saved_path}")
    except Exception as exc:
        # Non-fatal — don't abort the pipeline for a save failure
        state.errors.append(f"save_analysis failed: {exc}")
        if verbose:
            print(f"\n[WARN] Could not save analysis: {exc}")

    return state


# ── Display helpers ────────────────────────────────────────────────────────────

def _print_research_summary(research) -> None:
    """Print a compact summary of what the Researcher collected."""
    print("\n── Research Summary ──")
    if research.algo1_signals:
        s = research.algo1_signals
        print(f"  algo1 signals: {s.total_signals} total  "
              f"(BUY={s.long_count}, SELL={s.short_count}, HOLD={s.hold_count})")
        print(f"  algo1 top allocs: {[a.get('symbol') for a in s.top_allocations[:5]]}")
    else:
        print("  algo1 signals: none collected")

    if research.algo2_signals:
        s = research.algo2_signals
        print(f"  algo2 signals: {s.total_signals} total  "
              f"(long={s.long_count}, short={s.short_count}, neutral={s.hold_count})")
        print(f"  algo2 top allocs: {[a.get('symbol') for a in s.top_allocations[:5]]}")
    else:
        print("  algo2 signals: none collected")

    if research.notes:
        for note in research.notes:
            print(f"  [note] {note}")


def print_analysis(state: OrchestratorState) -> None:
    """Pretty-print the final AnalysisResult to stdout."""
    if state.analysis is None:
        print("[No analysis available]")
        if state.errors:
            for e in state.errors:
                print(f"  ERROR: {e}")
        return

    a = state.analysis
    print("\n" + "=" * 60)
    print(f"ALGO3 DAILY ANALYSIS  —  {a.run_date}")
    print("=" * 60)

    if a.insights:
        print("\nInsights:")
        for i, ins in enumerate(a.insights, 1):
            print(f"  {i}. {ins}")

    if a.anomalies:
        print("\nAnomalies:")
        for ano in a.anomalies:
            print(f"  ! {ano}")

    if a.strategy_comparison:
        print(f"\nStrategy Comparison:\n  {a.strategy_comparison}")

    if a.recommendations:
        print("\nRecommendations:")
        for rec in a.recommendations:
            print(f"  → {rec}")

    if state.errors:
        print("\nPipeline Errors:")
        for err in state.errors:
            print(f"  [ERR] {err}")