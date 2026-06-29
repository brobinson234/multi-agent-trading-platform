"""
algo3/state/schema.py — Typed data models for inter-agent state.

ResearchResult  — output of the Researcher agent (raw data summary)
AnalysisResult  — output of the Analyst agent (insights + recommendations)
OrchestratorState — top-level state passed through the full pipeline
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass
class SignalSummary:
    """Concise summary of one system's inference output for a date range."""
    system: str                         # "algo1" or "algo2"
    date_range: tuple[str, str]         # (earliest, latest) date seen
    total_signals: int
    long_count: int
    short_count: int
    hold_count: int
    symbols: list[str]
    top_allocations: list[dict]         # [{symbol, pct, signal}, ...]


@dataclass
class PerformanceSummary:
    """Recent portfolio performance extracted from strat_daily_portfolio or signal_pnl."""
    system: str
    metric_source: str                  # filename the data came from
    recent_twr: float | None            # most recent time-weighted return
    period_return: float | None         # return over the lookback window
    raw_rows: list[dict]                # last N rows of the performance file


@dataclass
class ResearchResult:
    """
    Output of the Researcher agent.
    Contains raw data summaries for both algo1 and algo2.
    """
    run_date: str                       # ISO date this research was gathered
    algo1_signals: SignalSummary | None
    algo2_signals: SignalSummary | None
    algo1_performance: PerformanceSummary | None
    algo2_performance: PerformanceSummary | None
    algo1_ledger_positions: list[dict]  # current open positions
    algo2_ledger_positions: list[dict]
    notes: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """
    Output of the Analyst agent.
    Contains Claude-generated insights derived from ResearchResult.
    """
    run_date: str
    insights: list[str]                 # key observations about current signals
    anomalies: list[str]                # anything unusual worth flagging
    strategy_comparison: str            # narrative comparing algo1 vs algo2 stance
    recommendations: list[str]          # actionable suggestions (monitoring focus, etc.)
    raw_response: str                   # full Claude response text


@dataclass
class OrchestratorState:
    """Top-level state object passed through the pipeline."""
    run_date: str = field(default_factory=lambda: date.today().isoformat())
    research: ResearchResult | None = None
    analysis: AnalysisResult | None = None
    errors: list[str] = field(default_factory=list)