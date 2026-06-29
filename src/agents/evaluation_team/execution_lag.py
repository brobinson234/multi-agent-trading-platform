# Portfolio excerpt — strategy-specific values redacted.
"""execution_lag.py — Surface real-fill execution-lag cost to the Director.

# What this is
A weekly evaluation-team worker that re-emits the standalone execution-lag
study (algo3/analysis/execution_lag/) as a worker JSON the Director can cite
under its payload-grounding constraint.

The standalone backfill pulls broker paper-account fill history and writes a
per-fill CSV. That CSV lets us compare the *real* aggregate fill cost against
the much smaller cost assumed in the live-trading config — a gap the Director
should know about. This module re-aggregates that same CSV into the standard
worker JSON shape (agent / run_date / phase / scope / absent flag) and drops it
into the weekly report dir so director.py picks it up.

# Post-audit framing
Per an internal integrity review, the headline aggregate cost is
**tail-fill dominated**: a handful of symbols with very high queue-wait fills
(lag_minutes >= 30) drag the average upward, while the bulk of fills cluster
near the bid/offer. The pragmatic working assumption going forward is the
PRAGMATIC_SLIPPAGE_BPS_PER_SIDE anchor below, with per-symbol tail offenders
(<SYMBOL> names) carrying materially higher per-side drag. We keep the legacy
low-anchor citation alongside (ratio_real_to_assumed) for back-compat and add a
ratio_real_to_pragmatic + normal/tail-window decomposition so the Director can
cite both framings.

# Source of truth
algo3/analysis/execution_lag/lag_fills.csv — produced by the standalone
backfill. v1 does NOT re-fetch from the broker API; the standalone script
is the historical pull. If the CSV is missing we emit `absent: True` and
return cleanly so weekly_review.py doesn't crash.

# Phase
research_characterization — descriptive only. We surface the gap (both the
legacy low-anchor framing AND the pragmatic anchor); we don't prescribe a fix.

# Output
{cfg.WEEKLY_REPORTS_DIR}/{run_date}/execution_lag.json
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from algo3 import eval_team_config as cfg
from algo3.agents.evaluation_team.shared.json_io import safe_write

# Source CSV produced by algo3/analysis/execution_lag/execution_lag_backfill.py
LAG_FILLS_CSV = cfg.THIS_DIR / "analysis" / "execution_lag" / "lag_fills.csv"

# Mirror the live-trading config's per-side slippage assumption. Hardcoded here
# (rather than imported) so this worker stays independent of the live-trading
# config — if the live assumption changes, the comparison anchor reported here
# should track the value used at the time of the backfill.
# NOTE: example/illustrative cost, not a production-measured figure.
ASSUMED_SLIPPAGE_BPS_PER_SIDE = 2.0

# Pragmatic working anchor per the integrity review. The headline aggregate is
# tail-dominated; the bulk of fills transact at far lower implicit cost. This is
# the conservative normal-window working assumption.
# NOTE: example/illustrative cost, not a production-measured figure.
PRAGMATIC_SLIPPAGE_BPS_PER_SIDE = 10.0

# Threshold (minutes) above which a fill counts as "tail" in the normal-vs-tail
# decomposition. Anchored at 30 min per the integrity-review writeup.
TAIL_LAG_MINUTES_THRESHOLD = 30.0

# Audit reference paths (citations the Director surfaces verbatim).
AUDIT_REFERENCE = "algo3/analysis/integrity_audit/out/INTEGRITY_REVIEW.md"
PER_SYMBOL_AUDIT_CSV = "algo3/analysis/integrity_audit/out/per_symbol_costs.csv"

# How many worst symbols to report under top_offenders_by_dollar_cost.
TOP_OFFENDERS_N = 8


# ── Aggregation ─────────────────────────────────────────────────────────────
def _aggregate(j: pd.DataFrame) -> dict:
    """Build the worker-JSON payload from the per-fill DataFrame.

    Mirrors the math in execution_lag_backfill._aggregate but reshapes the
    output to the worker-contract schema (nested objects under lag_minutes
    and adverse_drift_pct) so the Director can address sub-fields directly.
    """
    buys  = j[j["side"] == "buy"]
    sells = j[j["side"] == "sell"]

    total_notional = float(j["notional"].sum())
    total_cost     = float(j["dollar_cost"].sum())
    lag_cost_bps   = (total_cost / total_notional * 1e4) if total_notional > 0 else None

    lag_minutes = {
        "median": float(j["lag_minutes"].median()),
        "mean":   float(j["lag_minutes"].mean()),
        "p10":    float(j["lag_minutes"].quantile(0.10)),
        "p90":    float(j["lag_minutes"].quantile(0.90)),
    }
    adverse = {
        "median": float(j["adverse_drift_pct"].median()),
        "mean":   float(j["adverse_drift_pct"].mean()),
        "p10":    float(j["adverse_drift_pct"].quantile(0.10)),
        "p90":    float(j["adverse_drift_pct"].quantile(0.90)),
        "buy_median":  float(buys["adverse_drift_pct"].median())  if not buys.empty  else None,
        "sell_median": float(sells["adverse_drift_pct"].median()) if not sells.empty else None,
    }

    # Top offenders by absolute dollar_cost (most expensive symbols overall).
    by_sym = (
        j.groupby("symbol")
         .agg(dollar_cost=("dollar_cost", "sum"),
              median_drift_pct=("adverse_drift_pct", "median"),
              notional=("notional", "sum"),
              n_fills=("symbol", "size"))
         .reset_index()
         .sort_values("dollar_cost", ascending=False)
    )
    top_offenders = []
    for _, row in by_sym.head(TOP_OFFENDERS_N).iterrows():
        sym_notional = float(row["notional"])
        sym_cost = float(row["dollar_cost"])
        # bps_per_side = (dollar_cost / notional) * 1e4 — the per-symbol
        # implicit cost the Director can cite verbatim.
        bps_per_side = (sym_cost / sym_notional * 1e4) if sym_notional > 0 else None
        top_offenders.append({
            "symbol":           row["symbol"],
            "dollar_cost":      sym_cost,
            "median_drift_pct": float(row["median_drift_pct"] * 100),  # report in %
            "n_fills":          int(row["n_fills"]),
            "bps_per_side":     bps_per_side,
        })

    ratio = (lag_cost_bps / ASSUMED_SLIPPAGE_BPS_PER_SIDE) if (
        lag_cost_bps is not None and ASSUMED_SLIPPAGE_BPS_PER_SIDE > 0
    ) else None
    ratio_pragmatic = (lag_cost_bps / PRAGMATIC_SLIPPAGE_BPS_PER_SIDE) if (
        lag_cost_bps is not None and PRAGMATIC_SLIPPAGE_BPS_PER_SIDE > 0
    ) else None

    # ── Normal-vs-tail decomposition ──────────────────────────────────────
    # Partition fills at lag_minutes >= TAIL_LAG_MINUTES_THRESHOLD so the
    # Director can see whether the headline lag_cost_bps is driven by the
    # bulk of fills or by a small tail of long-queue fills.
    tail_mask = j["lag_minutes"] >= TAIL_LAG_MINUTES_THRESHOLD
    normal_df = j[~tail_mask]
    tail_df = j[tail_mask]

    def _bps(sub: pd.DataFrame) -> float | None:
        n = float(sub["notional"].sum())
        c = float(sub["dollar_cost"].sum())
        return (c / n * 1e4) if n > 0 else None

    lag_cost_bps_normal = _bps(normal_df)
    lag_cost_bps_tail = _bps(tail_df)
    n_fills_normal = int(len(normal_df))
    n_fills_tail = int(len(tail_df))

    # "Tail-dominated" heuristic: the tail-bucket bps exceeds the normal-bucket
    # bps by 2x AND the tail-bucket contributes >= 50% of total dollar_cost.
    tail_cost_share = (
        float(tail_df["dollar_cost"].sum()) / total_cost
        if total_cost > 0 else 0.0
    )
    aggregate_is_tail_dominated = bool(
        lag_cost_bps_normal is not None
        and lag_cost_bps_tail is not None
        and lag_cost_bps_tail > 2.0 * lag_cost_bps_normal
        and tail_cost_share >= 0.5
    )

    return {
        "n_fills":         int(len(j)),
        "n_buys":          int(len(buys)),
        "n_sells":         int(len(sells)),
        "date_range": {
            "start":    str(j["fill_date"].min()),
            "end":      str(j["fill_date"].max()),
            "n_dates":  int(j["fill_date"].nunique()),
        },
        "lag_minutes":          lag_minutes,
        "adverse_drift_pct":    adverse,
        "total_notional_usd":   total_notional,
        "total_dollar_cost_usd": total_cost,
        "lag_cost_bps":         lag_cost_bps,
        "assumed_slippage_bps_per_side": ASSUMED_SLIPPAGE_BPS_PER_SIDE,
        "pragmatic_slippage_bps_per_side": PRAGMATIC_SLIPPAGE_BPS_PER_SIDE,
        "ratio_real_to_assumed": ratio,
        "ratio_real_to_pragmatic": ratio_pragmatic,
        "aggregate_is_tail_dominated": aggregate_is_tail_dominated,
        "lag_cost_bps_normal_window": lag_cost_bps_normal,
        "lag_cost_bps_tail":          lag_cost_bps_tail,
        "n_fills_normal_window":      n_fills_normal,
        "n_fills_tail":               n_fills_tail,
        "tail_lag_minutes_threshold": TAIL_LAG_MINUTES_THRESHOLD,
        "top_offenders_by_dollar_cost": top_offenders,
        "audit_reference":      AUDIT_REFERENCE,
        "per_symbol_audit_csv": PER_SYMBOL_AUDIT_CSV,
    }


# ── Public entry ────────────────────────────────────────────────────────────
def run(run_date: date | None = None, write: bool = True) -> dict:
    """Build the execution-lag worker output for the given run_date.

    Reads the standalone backfill's per-fill CSV. If the CSV is missing or
    empty, returns an `absent: True` payload (still written to disk so
    director.py sees a consistent file shape) and does not crash.
    """
    rd = run_date or date.today()

    if not LAG_FILLS_CSV.exists():
        payload = {
            "agent":     "execution_lag",
            "run_date":  rd.isoformat(),
            "phase":     cfg.PHASE,
            "scope":     "broker_paper_fills",
            "absent":    True,
            "reason":    f"lag_fills.csv not found at {LAG_FILLS_CSV}",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if write:
            _write_payload(payload, rd)
        return payload

    try:
        df = pd.read_csv(LAG_FILLS_CSV)
    except Exception as e:
        payload = {
            "agent":     "execution_lag",
            "run_date":  rd.isoformat(),
            "phase":     cfg.PHASE,
            "scope":     "broker_paper_fills",
            "absent":    True,
            "reason":    f"failed to read lag_fills.csv: {type(e).__name__}: {e}",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if write:
            _write_payload(payload, rd)
        return payload

    # Normalise types — the CSV roundtrip can leave date columns as strings.
    df = df.dropna(subset=["lag_minutes", "adverse_drift_pct", "notional", "dollar_cost"]).copy()
    if df.empty:
        payload = {
            "agent":     "execution_lag",
            "run_date":  rd.isoformat(),
            "phase":     cfg.PHASE,
            "scope":     "broker_paper_fills",
            "absent":    True,
            "reason":    "lag_fills.csv has no usable rows",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if write:
            _write_payload(payload, rd)
        return payload

    df["side"] = df["side"].astype(str).str.lower()
    df["fill_date"] = pd.to_datetime(df["fill_date"]).dt.date

    agg = _aggregate(df)

    payload = {
        "agent":     "execution_lag",
        "run_date":  rd.isoformat(),
        "phase":     cfg.PHASE,
        "scope":     "broker_paper_fills",
        "absent":    False,
        "source":    str(LAG_FILLS_CSV),
        **agg,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    if write:
        _write_payload(payload, rd)
    return payload


def _write_payload(payload: dict, rd: date) -> Path:
    out_dir = cfg.WEEKLY_REPORTS_DIR / rd.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / cfg.OUTPUT_FILES["execution_lag"]
    return safe_write(out, payload)


# ── CLI ─────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-date", type=str, default=None,
                    help="Run date (YYYY-MM-DD), default today")
    ap.add_argument("--no-write", action="store_true",
                    help="Compute but do not write the JSON payload")
    args = ap.parse_args(argv)

    rd = date.fromisoformat(args.run_date) if args.run_date else None
    payload = run(run_date=rd, write=not args.no_write)
    if payload.get("absent"):
        print(f"[execution_lag] absent: {payload.get('reason')}")
        return 0
    print(
        f"[execution_lag] run_date={payload['run_date']} "
        f"n_fills={payload.get('n_fills', 0)} "
        f"lag_cost_bps={payload.get('lag_cost_bps', 0):.2f} "
        f"ratio_real_to_assumed={payload.get('ratio_real_to_assumed', 0):.2f}x"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
