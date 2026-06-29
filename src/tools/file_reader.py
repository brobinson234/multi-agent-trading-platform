# Portfolio excerpt — strategy-specific values redacted.
"""
algo3/tools/file_reader.py — Tool definitions and implementations for reading
algo1 and algo2 data files.

These are passed to Claude as tool definitions.  When Claude calls one of these
tools the orchestrator dispatches to the matching Python function and returns
the result as a tool_result message.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from algo3.config import (
    ALGO1_LOGS, ALGO1_OUT, ALGO1_ALLOC_SELECT, ALGO1_PORTFOLIO, ALGO1_LEDGER,
    ALGO2_LOGS, ALGO2_OUT, ALGO2_ALLOC, ALGO2_SIGNAL_PNL, ALGO2_LEDGER,
    CSV_MAX_ROWS, LOOKBACK_DAYS,
    REVIEW_SUMMARY_PATH, DAILY_BRIEF_LATEST,
)

# ── Tool schema definitions (passed to Claude) ────────────────────────────────

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "read_review_summary",
        "description": (
            "Read review_summary_latest.json — the synthesized output of today's "
            "algo3 review pipeline. This is the primary source of truth for the "
            "current state of the system: active strategies per track, today's "
            "synthesized allocation, signal-quality diagnostics, cross-track "
            "conflicts, and pipeline staleness flags. Read this BEFORE any "
            "raw inference files."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_daily_brief",
        "description": (
            "Read the most recent daily_trade_brief_latest.md — a markdown summary "
            "of today's recommended allocation, near-exit positions, conflicts, "
            "signal-quality diagnostics, and rule-based trading guidance. "
            "Returns the full markdown content. Returns an error message if the "
            "file does not exist (e.g., on the very first run before brief "
            "generation has happened)."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_inference_files",
        "description": (
            "List recent inference (signal) CSV files for algo1 or algo2. "
            "Returns filenames and their date ranges so the analyst knows what "
            "data is available."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "system": {
                    "type": "string",
                    "enum": ["algo1", "algo2"],
                    "description": "Which system's logs to inspect.",
                },
                "days": {
                    "type": "integer",
                    "description": "How many calendar days back to look. Default 14.",
                },
            },
            "required": ["system"],
        },
    },
    {
        "name": "read_inference_file",
        "description": (
            "Read a specific inference CSV file and return a JSON summary of its "
            "signals. For algo1 use infer_YYYY-MM-DD.csv or regime_infer_YYYY-MM-DD.csv. "
            "For algo2 use regime_infer_YYYY-MM-DD.csv or momentum_infer_YYYY-MM-DD.csv."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "system": {
                    "type": "string",
                    "enum": ["algo1", "algo2"],
                },
                "filename": {
                    "type": "string",
                    "description": "Exact filename, e.g. 'infer_2026-04-09.csv'.",
                },
            },
            "required": ["system", "filename"],
        },
    },
    {
        "name": "read_allocations",
        "description": (
            "Read the current allocation CSV for algo1 (track-A strategy) or algo2 "
            "(vol-targeted allocation). Returns today_plan rows showing what "
            "each symbol is allocated."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "system": {
                    "type": "string",
                    "enum": ["algo1", "algo2"],
                },
            },
            "required": ["system"],
        },
    },
    {
        "name": "read_portfolio_performance",
        "description": (
            "Read recent portfolio performance data. For algo1 reads "
            "strat_daily_portfolio.csv (track-A equity curve). For algo2 reads "
            "signal_pnl_baseline.csv (signal-quality P&L)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "system": {
                    "type": "string",
                    "enum": ["algo1", "algo2"],
                },
                "days": {
                    "type": "integer",
                    "description": "How many recent rows to return. Default 20.",
                },
            },
            "required": ["system"],
        },
    },
    {
        "name": "read_ledger",
        "description": (
            "Read the current open positions ledger for algo1 or algo2. "
            "Shows symbols held, entry prices, and stop levels."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "system": {
                    "type": "string",
                    "enum": ["algo1", "algo2"],
                },
            },
            "required": ["system"],
        },
    },
    {
        "name": "read_honest_performance",
        "description": (
            "Read a condensed view of analysis/integrity_audit/out/honest_performance.csv — "
            "the integrity-audit net-of-cost ground truth for per-strategy performance "
            "(cumret / Sharpe / max-DD / total-cost across multiple cost models: gross, "
            "low-cost, meas_aggregate, per_symbol, inference_per_sym). Since the price-source "
            "cutover, strategy_pnl_latest.csv is no longer price-corrupted "
            "(agreement defaults to the resolved price source); the remaining difference "
            "vs honest_performance is COST-MODEL only (production marks at the low-cost "
            "assumption, honest_performance at per-symbol measured). Prefer honest_performance for "
            "NET-OF-COST citations and when contrasting the low-cost model against the "
            "pragmatic measured-cost anchor. Returns header + summary rows (not the full file) to "
            "keep the tool result token-light. Returns a short 'NOT AVAILABLE' string when "
            "the audit file is missing — does NOT raise."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_horizon_comparison",
        "description": (
            "Read a condensed view of analysis/integrity_audit/out/horizon_comparison.md — "
            "the daily-rebalance vs weekly-hold horizon comparison from the "
            "integrity audit. Surfaces the horizon-edge dispersion (in pp) per strategy so "
            "the analyst can flag horizon-cadence mismatches (e.g. one track is daily-only, "
            "combined-track variants are weekly-preferred). Returns header + side-by-side "
            "ranking table only — not the full markdown. Returns a short 'NOT AVAILABLE' "
            "string when the file is missing — does NOT raise."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]


# ── Tool implementations ───────────────────────────────────────────────────────

def read_review_summary() -> str:
    """Return the full review_summary_latest.json content as a JSON string."""
    if not REVIEW_SUMMARY_PATH.exists():
        return json.dumps({"error": f"Review summary not found: {REVIEW_SUMMARY_PATH}"})
    try:
        return REVIEW_SUMMARY_PATH.read_text(encoding="utf-8")
    except Exception as e:
        return json.dumps({"error": f"Failed to read review summary: {e}"})


def read_daily_brief() -> str:
    """Return the markdown content of daily_trade_brief_latest.md."""
    if not DAILY_BRIEF_LATEST.exists():
        return json.dumps({
            "error": f"Daily trade brief not found: {DAILY_BRIEF_LATEST}",
            "note": "On the very first run the brief may not yet exist. "
                    "Proceed with review_summary_latest.json as the primary source.",
        })
    try:
        return DAILY_BRIEF_LATEST.read_text(encoding="utf-8")
    except Exception as e:
        return json.dumps({"error": f"Failed to read daily brief: {e}"})


def list_inference_files(system: str, days: int = LOOKBACK_DAYS) -> str:
    logs_dir = ALGO1_LOGS if system == "algo1" else ALGO2_LOGS
    cutoff = date.today() - timedelta(days=days)

    patterns = (
        ["infer_????-??-??.csv", "regime_infer_????-??-??.csv"]
        if system == "algo1"
        else ["regime_infer_????-??-??.csv", "momentum_infer_????-??-??.csv"]
    )

    found: list[dict] = []
    for pattern in patterns:
        for p in sorted(logs_dir.glob(pattern)):
            # Extract date from filename
            stem = p.stem
            date_part = stem.rsplit("_", 1)[-1]
            try:
                file_date = date.fromisoformat(date_part)
            except ValueError:
                continue
            if file_date >= cutoff:
                size_kb = round(p.stat().st_size / 1024, 1)
                found.append({"file": p.name, "date": date_part, "size_kb": size_kb})

    return json.dumps({"system": system, "files": found, "count": len(found)}, indent=2)


def read_inference_file(system: str, filename: str) -> str:
    logs_dir = ALGO1_LOGS if system == "algo1" else ALGO2_LOGS
    path = logs_dir / filename

    if not path.exists():
        return json.dumps({"error": f"File not found: {path}"})

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as e:
        return json.dumps({"error": str(e)})

    # Build a compact summary
    summary: dict[str, Any] = {
        "file": filename,
        "rows": len(df),
        "columns": df.columns.tolist(),
    }

    # Signal breakdown if side/signal column present
    sig_col = next((c for c in ["side", "signal", "final_signal"] if c in df.columns), None)
    if sig_col:
        summary["signal_counts"] = df[sig_col].value_counts().to_dict()

    # Symbol list
    if "symbol" in df.columns:
        summary["symbols"] = sorted(df["symbol"].unique().tolist())

    # Sample rows (tail = most recent)
    summary["sample_rows"] = (
        df.tail(CSV_MAX_ROWS)
        .to_dict(orient="records")
    )

    return json.dumps(summary, default=str, indent=2)


def read_allocations(system: str) -> str:
    path = ALGO1_ALLOC_SELECT if system == "algo1" else ALGO2_ALLOC

    if not path.exists():
        return json.dumps({"error": f"Allocation file not found: {path}"})

    try:
        df = pd.read_csv(path)
    except Exception as e:
        return json.dumps({"error": str(e)})

    # For algo1: return today_plan rows, sorted by track-A alloc descending
    if system == "algo1":
        today = df[df.get("note", df.get("note", pd.Series(dtype=str))) == "today_plan"] \
                if "note" in df.columns else df[df["date"] == df["date"].max()]
        pct_col = "pct_trackA" if "pct_trackA" in df.columns else df.columns[-2]
        result = (
            today[["date", "symbol", pct_col]]
            .sort_values(pct_col, ascending=False)
            .head(CSV_MAX_ROWS)
            .to_dict(orient="records")
        )
        return json.dumps({"system": "algo1", "strategy": "track-A", "allocations": result}, default=str)

    # For algo2: return the most recent date rows
    latest_date = df["date"].max() if "date" in df.columns else None
    if latest_date:
        today = df[df["date"] == latest_date]
    else:
        today = df.tail(CSV_MAX_ROWS)

    pct_col = "pct_trackB" if "pct_trackB" in df.columns else df.columns[-1]
    result = (
        today[["date", "symbol", pct_col]]
        .sort_values(pct_col, ascending=False)
        .head(CSV_MAX_ROWS)
        .to_dict(orient="records")
    )
    return json.dumps({"system": "algo2", "allocations": result}, default=str)


def read_portfolio_performance(system: str, days: int = 20) -> str:
    path = ALGO1_PORTFOLIO if system == "algo1" else ALGO2_SIGNAL_PNL

    if not path.exists():
        return json.dumps({"error": f"Performance file not found: {path}"})

    try:
        df = pd.read_csv(path)
    except Exception as e:
        return json.dumps({"error": str(e)})

    # For algo1: filter to the primary track-A strategy if present
    if system == "algo1" and "strategy" in df.columns:
        df = df[df["strategy"] == "track-A"]

    rows = df.tail(days).to_dict(orient="records")
    return json.dumps(
        {"system": system, "rows_returned": len(rows), "data": rows},
        default=str, indent=2,
    )


def read_ledger(system: str) -> str:
    path = ALGO1_LEDGER if system == "algo1" else ALGO2_LEDGER

    if not path.exists():
        return json.dumps({"error": f"Ledger not found: {path}", "positions": []})

    try:
        df = pd.read_csv(path)
    except Exception as e:
        return json.dumps({"error": str(e)})

    return json.dumps(
        {"system": system, "positions": df.to_dict(orient="records")},
        default=str, indent=2,
    )


# ── Integrity-audit readers ────────────────────────────────────────────────────
# Lightweight grounding tools for the analyst so it can cite honest_performance.csv
# and horizon_comparison.md rather than rely on stale review_summary numbers.
# Both helpers degrade gracefully when the audit out/ directory is missing.

# Repo root is three parents up from this file: algo3/tools/file_reader.py
_REPO_ROOT = Path(__file__).resolve().parents[2]
_INTEGRITY_OUT = _REPO_ROOT / "algo3" / "analysis" / "integrity_audit" / "out"
HONEST_PERFORMANCE_PATH = _INTEGRITY_OUT / "honest_performance.csv"
HORIZON_COMPARISON_PATH = _INTEGRITY_OUT / "horizon_comparison.md"


def read_honest_performance() -> str:
    """Return a condensed view of honest_performance.csv.

    Reads analysis/integrity_audit/out/honest_performance.csv and returns a small
    summary (header + a representative slice per cost_model) so the analyst can
    ground citations without paying for the full file in tokens. Degrades to a
    short 'NOT AVAILABLE' string when the audit file is absent.
    """
    if not HONEST_PERFORMANCE_PATH.exists():
        return f"NOT AVAILABLE: {HONEST_PERFORMANCE_PATH}"

    try:
        df = pd.read_csv(HONEST_PERFORMANCE_PATH)
    except Exception as e:
        return json.dumps({
            "error": f"Failed to read honest_performance.csv: {e}",
            "path": str(HONEST_PERFORMANCE_PATH),
        })

    summary: dict[str, Any] = {
        "source": str(HONEST_PERFORMANCE_PATH),
        "note": (
            "Integrity-audit ground truth. SUPERSEDES "
            "strategy_pnl_latest.csv for performance citations. Cost models: "
            "gross (no cost), low-cost (legacy assumption), meas_aggregate / "
            "per_symbol / inference_per_sym (audit-measured cost tier)."
        ),
        "columns": df.columns.tolist(),
        "rows_total": len(df),
    }

    # Slice 1: focus on live-selectable strategies (algo2 + combined) per the
    # integrity-review live-selectable set; algo1 rows are repetitive and
    # primary-track-tier.
    live_tracks = {"algo2", "combined"}
    if "track" in df.columns:
        live_df = df[df["track"].isin(live_tracks)]
    else:
        live_df = df

    # Cap rows hard so a future schema expansion can't blow the token budget.
    live_rows = live_df.head(CSV_MAX_ROWS).to_dict(orient="records")
    summary["live_selectable_rows"] = live_rows
    summary["live_selectable_row_count"] = len(live_rows)

    # Slice 2: headline-per-strategy at the low-cost model so the analyst has an
    # easy anchor for the legacy cost model citation.
    if {"strategy", "cost_model"}.issubset(df.columns):
        headline = (
            df[df["cost_model"] == "low-cost"]
            .drop_duplicates(subset=["track", "strategy"])
            .head(CSV_MAX_ROWS)
            .to_dict(orient="records")
        )
        summary["headline_low_cost_per_strategy"] = headline

    return json.dumps(summary, default=str, indent=2)


def read_horizon_comparison() -> str:
    """Return a condensed view of horizon_comparison.md.

    Reads analysis/integrity_audit/out/horizon_comparison.md and returns the
    side-by-side ranking table + interpretation section. Skips any verbose
    appendices to keep the result token-light. Degrades to a short
    'NOT AVAILABLE' string when the file is absent.
    """
    if not HORIZON_COMPARISON_PATH.exists():
        return f"NOT AVAILABLE: {HORIZON_COMPARISON_PATH}"

    try:
        text = HORIZON_COMPARISON_PATH.read_text(encoding="utf-8")
    except Exception as e:
        return json.dumps({
            "error": f"Failed to read horizon_comparison.md: {e}",
            "path": str(HORIZON_COMPARISON_PATH),
        })

    # Keep through the Interpretation section; drop anything after a second-level
    # heading that follows it. This keeps the output well under 4K tokens.
    lines = text.splitlines()
    out_lines: list[str] = []
    seen_interpretation = False
    for ln in lines:
        # Stop at any new H2 that comes AFTER we've seen Interpretation.
        if seen_interpretation and ln.startswith("## ") and "Interpretation" not in ln:
            break
        if ln.strip().lower().startswith("## interpretation"):
            seen_interpretation = True
        out_lines.append(ln)

    condensed = "\n".join(out_lines).strip()
    # Hard cap as a belt-and-braces token guard.
    MAX_CHARS = 6000
    if len(condensed) > MAX_CHARS:
        condensed = condensed[:MAX_CHARS] + "\n\n[...truncated; see full file at " + str(HORIZON_COMPARISON_PATH) + "]"
    return condensed


# ── Dispatcher ─────────────────────────────────────────────────────────────────

TOOL_HANDLERS: dict[str, Any] = {
    "read_review_summary":      read_review_summary,
    "read_daily_brief":         read_daily_brief,
    "list_inference_files":     list_inference_files,
    "read_inference_file":      read_inference_file,
    "read_allocations":         read_allocations,
    "read_portfolio_performance": read_portfolio_performance,
    "read_ledger":              read_ledger,
    "read_honest_performance":  read_honest_performance,
    "read_horizon_comparison":  read_horizon_comparison,
}


# ── Per-agent tool subsets ────────────────────────────────────────────────────
# Agents read review_summary_latest.json as primary input.
# Inference-file / portfolio-performance tools are NOT exposed to the
# Researcher (review pipeline already synthesizes this data) — keeping them in
# TOOL_HANDLERS for backward compatibility and one-off debugging.

def _filter_tools(names: list[str]) -> list[dict]:
    return [t for t in TOOL_DEFINITIONS if t["name"] in names]


# Researcher: reads the synthesized review summary only. External research
# (news/macro/options) is prose-driven for now since no external-data tools
# exist in this codebase. Re-reading raw inference files is forbidden by spec.
RESEARCHER_TOOLS: list[dict] = _filter_tools([
    "read_review_summary",
])

# Analyst: reads the review summary, the daily brief (its peer's draft to
# critique), the live allocation CSV, and both ledgers. Does NOT re-read raw
# inference files — the review summary already aggregates them.
# Also exposes read_honest_performance + read_horizon_comparison so the analyst
# can ground performance citations on the integrity-audit ground truth rather
# than the inflated strategy_pnl_latest numbers in review_summary.
ANALYST_TOOLS: list[dict] = _filter_tools([
    "read_review_summary",
    "read_daily_brief",
    "read_allocations",
    "read_ledger",
    "read_honest_performance",
    "read_horizon_comparison",
])


def dispatch(tool_name: str, tool_input: dict) -> str:
    """Execute a tool call and return the string result."""
    handler = TOOL_HANDLERS.get(tool_name)
    if handler is None:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    try:
        return handler(**tool_input)
    except Exception as e:
        return json.dumps({"error": f"{tool_name} failed: {e}"})
