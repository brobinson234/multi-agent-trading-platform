# Portfolio excerpt — strategy-specific values redacted.
"""Drift Characterization Agent — baseline collection, NOT alerting.

Per project_goals.md: thresholds for "drift detected" cannot be set yet
because baselines do not exist. This agent's job in the current research
phase is to *collect* per-feature drift measurements every week so the
distribution-of-drift can be understood. A monitoring phase comes later.

# What it measures (no thresholds, no severity classifications)
1. **Feature drift (PSI):** For each (symbol, OBS_FEATURE), compute the
   Population Stability Index between the current 30-day feature distribution
   and the training-window snapshot. PSI is reported as a raw float.
2. **Prediction distribution snapshot:** Current 30-day distribution of
   sig / bias / pos_frac / buf_scale (from infer logs). Reported as raw
   counts. No training-period reference yet — historical training-time
   action distributions are not preserved on disk. The current dist is
   recorded so future runs can measure week-over-week shifts.
3. **Realized vs training Sharpe:** Current 20-day rolling Sharpe of
   inference-time-price returns, compared to `rl_train_sharpe` from the
   most-recent splityear_summary entry for the symbol. Reported as raw
   delta.

# Scope (v1)
track-A model only — matches the per-symbol training snapshots that already
exist at algo3/snapshots/training/{SYM}.json.

# Scope expansion (planned, NOT in v1)
track-B regime model: would need (a) track-B-specific training snapshots
covering the regime feature set, and (b) historical track-B inference logs.
When ready, add a `track_b_regime` branch that mirrors the model logic with
the regime feature set.

# Phase discipline
Output is purely observational. Words "moderate", "severe", "alert" do not
appear. The Director may surface the largest PSI values to draw attention,
but cannot label them as problematic.

# Integrity-audit caveat
Per an internal integrity review (a fraction of older infer_csv `price` cells
were off by more than the tolerance), the realized-Sharpe leg now sources its
prices via the shared priority-resolved loader
(tier-1 > tier-2 > infer_csv > close). Spurious single-day moves with
|pct_change| > 0.15 are dropped and counted. PSI and prediction-distribution
outputs are unchanged because they read OBS_FEATURE-tier data not flagged by
the audit. Each per-symbol Sharpe row now carries `price_source` and
`n_outliers_dropped` provenance fields; a top-level `integrity_audit_ref`
records the review path.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from algo3 import eval_team_config as cfg
from algo3.agents.evaluation_team.shared.artifact_reader import (
    load_algo1_dqn_inferences, load_splityear_summaries, load_training_snapshot,
    load_training_manifest,
)
# Priority-resolved price loader (tier-1 > tier-2 > infer_csv > close).
# Degrades gracefully when artifact_reader hasn't shipped the helper yet —
# we fall back to raw infer_csv price and tag the source accordingly.
try:
    from algo3.agents.evaluation_team.shared.artifact_reader import (
        load_priority_resolved_prices as _load_priority_resolved_prices,
    )
except ImportError:
    _load_priority_resolved_prices = None  # type: ignore[assignment]
from algo3.agents.evaluation_team.shared.json_io import safe_write
from algo3.tools.backfill_training_snapshots import (
    _aggregate_30s_to_daily, _add_features,
    CONTINUOUS_FEATURES, BOOLEAN_FEATURES,
)


# Path to the integrity review writeup that motivated this loader change.
INTEGRITY_AUDIT_REF = "analysis/integrity_audit/out/INTEGRITY_REVIEW.md"
# Threshold for rejecting spurious daily pct_changes (belt-and-braces defense
# against residual infer_csv corruption — see the integrity review).
_DAILY_RETURN_OUTLIER_THRESHOLD = 0.15


# ── PSI computation ─────────────────────────────────────────────────────────
def _psi(reference_counts: list[int], reference_total: int,
         current_values: pd.Series, bin_edges: list[float]) -> float | None:
    """Population Stability Index between training reference and current values.

    PSI = Σ (current_pct - reference_pct) * ln(current_pct / reference_pct)

    Uses Laplace smoothing (1e-6 floor) to avoid log(0). Bins are the same as
    in the training snapshot — required for the comparison to make sense.
    """
    cur = current_values.replace([np.inf, -np.inf], np.nan).dropna()
    if cur.empty or reference_total == 0:
        return None
    cur_counts, _ = np.histogram(cur.to_numpy(), bins=bin_edges)
    cur_total = int(cur_counts.sum())
    if cur_total == 0:
        return None
    eps = 1e-6
    ref_pct = (np.asarray(reference_counts, dtype=float) / reference_total) + eps
    cur_pct = (cur_counts.astype(float) / cur_total) + eps
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


# ── Per-symbol drift ────────────────────────────────────────────────────────
def _drift_for_symbol(symbol: str, run_date: date,
                       current_window_days: int) -> dict | None:
    snap = load_training_snapshot(symbol)
    if snap is None:
        return None

    daily = _aggregate_30s_to_daily(symbol)
    if daily is None or daily.empty:
        return None
    feat = _add_features(daily)
    feat = feat[feat["date"] <= run_date]
    current = feat.tail(current_window_days)
    if current.empty:
        return None

    feat_obs: list[dict] = []
    snap_features = snap["features"]
    for col in CONTINUOUS_FEATURES:
        ref = snap_features.get(col, {})
        hist = ref.get("histogram") or {}
        bin_edges = hist.get("bin_edges")
        counts    = hist.get("counts")
        if not bin_edges or not counts:
            feat_obs.append({"feature": col, "psi": None, "current_n": 0,
                              "note": "no training histogram"})
            continue
        psi = _psi(counts, sum(counts), current[col], bin_edges)
        feat_obs.append({
            "feature":           col,
            "psi":               psi,
            "training_mean":     ref.get("mean"),
            "current_mean":      float(current[col].dropna().mean()) if current[col].notna().any() else None,
            "training_std":      ref.get("std"),
            "current_std":       float(current[col].dropna().std()) if current[col].notna().any() else None,
            "current_n":         int(current[col].notna().sum()),
        })
    for col in BOOLEAN_FEATURES:
        ref = snap_features.get(col, {})
        cur = current[col].dropna()
        if cur.empty:
            feat_obs.append({"feature": col, "current_true_fraction": None,
                              "training_true_fraction": ref.get("true_fraction"),
                              "true_fraction_delta": None})
            continue
        cur_frac = float(cur.astype(bool).mean())
        ref_frac = ref.get("true_fraction")
        feat_obs.append({
            "feature":                  col,
            "training_true_fraction":   ref_frac,
            "current_true_fraction":    cur_frac,
            "true_fraction_delta":      (cur_frac - ref_frac) if ref_frac is not None else None,
        })

    return {
        "symbol":           symbol,
        "training_date":    snap["training_date_proxy"],
        "current_window_days_requested": current_window_days,
        "current_window_days_actual":    int(len(current)),
        "weeks_of_data_since_training":  _weeks_since(snap["training_date_proxy"], run_date),
        "feature_observations":          feat_obs,
        "confidence":                    cfg.confidence_from_n(len(current)),
    }


def _weeks_since(training_date_str: str, run_date: date) -> int:
    td = date.fromisoformat(training_date_str)
    return max(0, (run_date - td).days // 7)


# ── Prediction-distribution snapshot ────────────────────────────────────────
def _prediction_snapshot(df_infer: pd.DataFrame, window_days: int,
                          run_date: date) -> dict:
    if df_infer is None or df_infer.empty:
        return {"n_rows": 0}
    df = df_infer.copy()
    if "model_kind" in df.columns:
        df = df[df["model_kind"].astype(str).str.lower() == "general"]
    df["date_bar"] = pd.to_datetime(df["date_bar"], errors="coerce").dt.date
    cutoff = run_date - timedelta(days=window_days * 2)  # liberal cutoff; trading days != calendar
    df = df[(df["date_bar"].notna()) & (df["date_bar"] <= run_date) & (df["date_bar"] >= cutoff)]
    for col in ("sig", "pos_frac", "buf_scale"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.empty:
        return {"n_rows": 0}

    def _dist(s: pd.Series) -> dict:
        if s.dropna().empty:
            return {}
        return {str(k): int(v) for k, v in s.value_counts(dropna=True).items()}

    return {
        "n_rows":         int(len(df)),
        "date_min":       str(df["date_bar"].min()),
        "date_max":       str(df["date_bar"].max()),
        "sig_dist":       _dist(df["sig"]),
        "bias_dist":      _dist(df.get("bias", pd.Series(dtype=object))),
        "pos_frac_dist":  _dist(df.get("pos_frac", pd.Series(dtype=float))),
        "buf_scale_dist": _dist(df.get("buf_scale", pd.Series(dtype=float))),
        "note": "Snapshot of current distribution. No training-period reference is preserved on disk; week-over-week comparison becomes available after the second weekly run.",
    }


# ── Realized vs training Sharpe ────────────────────────────────────────────
def _resolve_price_column(df_sym: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, str]:
    """Merge in `price_resolved` from the shared priority loader when available.

    Returns the augmented DataFrame and the dominant `price_source` label.
    Falls back to the raw infer_csv `price` column with source='infer_csv'
    when the priority loader is unavailable or returns nothing for this symbol.
    """
    if _load_priority_resolved_prices is None or df_sym is None or df_sym.empty:
        return df_sym, "infer_csv"
    try:
        dates = pd.to_datetime(df_sym["date_bar"], errors="coerce").dt.date.dropna()
        if dates.empty:
            return df_sym, "infer_csv"
        resolved = _load_priority_resolved_prices(
            symbols=[symbol], start=dates.min(), end=dates.max(),
        )
    except Exception:
        return df_sym, "infer_csv"
    if resolved is None or getattr(resolved, "empty", True):
        return df_sym, "infer_csv"
    try:
        # Normalize keys for the merge.
        left = df_sym.copy()
        left["_date_key"] = pd.to_datetime(left["date_bar"], errors="coerce").dt.date
        right = resolved.copy()
        if "symbol" in right.columns:
            right = right[right["symbol"].astype(str).str.upper() == symbol.upper()]
        right["_date_key"] = pd.to_datetime(right["date"], errors="coerce").dt.date \
            if "date" in right.columns else right.get("_date_key")
        keep_cols = [c for c in ("_date_key", "price_resolved", "price_source") if c in right.columns]
        if "price_resolved" not in keep_cols:
            return df_sym, "infer_csv"
        merged = left.merge(right[keep_cols], on="_date_key", how="left")
        merged = merged.drop(columns=["_date_key"], errors="ignore")
        # Dominant source = mode of price_source over the rows we will actually use.
        if "price_source" in merged.columns and merged["price_source"].notna().any():
            dominant = str(merged["price_source"].dropna().mode().iloc[0])
        else:
            dominant = "infer_csv"
        return merged, dominant
    except Exception:
        return df_sym, "infer_csv"


def _realized_minus_training_sharpe(df_infer_sym: pd.DataFrame,
                                     sy_row: pd.Series | None,
                                     symbol: str = "",
                                     window: int = 20) -> dict:
    base = {
        "current_20d_sharpe": None,
        "training_sharpe":    None,
        "delta":              None,
        "price_source":       "infer_csv",
        "n_outliers_dropped": 0,
        "integrity_audit_ref": INTEGRITY_AUDIT_REF,
    }
    if df_infer_sym is None or df_infer_sym.empty:
        return base
    # Filter to general model kind and required columns first.
    df_sym = df_infer_sym[
        df_infer_sym.get("model_kind", "general").astype(str).str.lower() == "general"
    ].copy()
    if df_sym.empty:
        return base
    # Resolve prices via the shared priority loader when available; otherwise
    # fall back to raw infer_csv `price` (with source='infer_csv').
    df_sym, dominant_source = _resolve_price_column(df_sym, symbol)
    price_col = "price_resolved" if "price_resolved" in df_sym.columns else "price"
    cols = ["date_bar", price_col]
    df = (
        df_sym[cols]
        .dropna()
        .drop_duplicates(subset=["date_bar"])
        .sort_values("date_bar")
    )
    if len(df) < window + 1:
        return {
            **base,
            "price_source": dominant_source,
            "note":         "insufficient inference history",
        }
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=[price_col])
    rets = df[price_col].pct_change().dropna()
    # Belt-and-braces: reject |daily return| > 15% as spurious (integrity review).
    outlier_mask = rets.abs() > _DAILY_RETURN_OUTLIER_THRESHOLD
    n_outliers = int(outlier_mask.sum())
    rets = rets[~outlier_mask]
    tail = rets.tail(window)
    sharpe = float(tail.mean() / tail.std() * np.sqrt(252)) if (not tail.empty and tail.std() > 0) else None
    train_sh = None
    if sy_row is not None:
        v = sy_row.get("rl_train_sharpe")
        try:
            train_sh = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None
        except (TypeError, ValueError):
            train_sh = None
    delta = (sharpe - train_sh) if (sharpe is not None and train_sh is not None) else None
    return {
        "current_20d_sharpe":  sharpe,
        "training_sharpe":     train_sh,
        "delta":               delta,
        "price_source":        dominant_source,
        "n_outliers_dropped":  n_outliers,
        "integrity_audit_ref": INTEGRITY_AUDIT_REF,
    }


# ── Public entry point ─────────────────────────────────────────────────────
def run(run_date: date | None = None, write: bool = True) -> dict:
    rd = run_date or date.today()

    manifest = load_training_manifest()
    if not manifest:
        payload = {
            "agent":    "drift_characterization",
            "run_date": rd.isoformat(),
            "phase":    cfg.PHASE,
            "scope":    "track_a_model",
            "mode":     "baseline_collection",
            "warnings": ["no training snapshots manifest found"],
            "observations": [],
        }
        if write:
            _write(payload, rd)
        return payload

    symbols = [e["symbol"] for e in manifest["entries"]]

    df_infer = load_algo1_dqn_inferences(start=rd - timedelta(days=120), end=rd)

    df_sy = load_splityear_summaries()
    sy_by_sym: dict[str, pd.Series] = {}
    if df_sy is not None and not df_sy.empty:
        # Pick the most-recent splityear row per symbol (last experiment wins by sort)
        df_sy_sorted = df_sy.sort_values("experiment")
        for sym, sub in df_sy_sorted.groupby("symbol"):
            sy_by_sym[sym] = sub.iloc[-1]

    observations: list[dict] = []
    warnings: list[str] = []
    for sym in symbols:
        try:
            drift = _drift_for_symbol(sym, rd, cfg.DRIFT_CURRENT_WINDOW_DAYS)
            if drift is None:
                continue
            df_sym = None
            if df_infer is not None and not df_infer.empty:
                df_sym = df_infer[df_infer["symbol"] == sym].copy()
            sy = sy_by_sym.get(sym)
            sharpe_block = _realized_minus_training_sharpe(df_sym, sy, symbol=sym)
            drift["realized_vs_training_sharpe"] = sharpe_block
            drift["prediction_distribution"]     = _prediction_snapshot(df_sym, cfg.DRIFT_CURRENT_WINDOW_DAYS, rd) if df_sym is not None else {"n_rows": 0}
            # Per-symbol warning when the dominant price_source is not a
            # high-quality leg (tier-1 or tier-2).
            src = str(sharpe_block.get("price_source") or "")
            if src not in ("snap_mid", "alpaca_backfill"):
                sym_warnings = drift.setdefault("warnings", [])
                sym_warnings.append(
                    f"realized Sharpe sourced from price_source={src!r}; "
                    f"see {INTEGRITY_AUDIT_REF}"
                )
            observations.append(drift)
        except Exception as e:
            warnings.append(f"{sym}: {type(e).__name__}: {e}")

    payload = {
        "agent":     "drift_characterization",
        "run_date":  rd.isoformat(),
        "phase":     cfg.PHASE,
        "scope":     "track_a_model",
        "mode":      "baseline_collection",
        "mode_note": "Observations only. Thresholds will be set after baseline accumulation completes; see project_goals.md phase transition criteria.",
        "current_window_days":  cfg.DRIFT_CURRENT_WINDOW_DAYS,
        "n_observations":       len(observations),
        "observations":         observations,
        "universe_summary":     _universe_summary(observations),
        "warnings":             warnings,
        "integrity_audit_ref":  INTEGRITY_AUDIT_REF,
        "generated_at":         datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if write:
        _write(payload, rd)
    return payload


def _universe_summary(observations: list[dict]) -> dict:
    """Top PSI values across the universe — surfaced raw, not labelled."""
    flat: list[tuple[str, str, float]] = []
    for obs in observations:
        sym = obs["symbol"]
        for f in obs.get("feature_observations", []):
            psi = f.get("psi")
            if psi is None:
                continue
            flat.append((sym, f["feature"], psi))
    if not flat:
        return {"n_observations": 0}
    flat.sort(key=lambda t: -t[2])
    return {
        "n_psi_observations": len(flat),
        "psi_median":         float(np.median([t[2] for t in flat])),
        "psi_p75":            float(np.percentile([t[2] for t in flat], 75)),
        "psi_p95":            float(np.percentile([t[2] for t in flat], 95)),
        "highest_psi": [
            {"symbol": s, "feature": f, "psi": v} for s, f, v in flat[:10]
        ],
    }


def _write(payload: dict, rd: date) -> Path:
    out_dir = cfg.WEEKLY_REPORTS_DIR / rd.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    return safe_write(out_dir / cfg.OUTPUT_FILES["drift_characterization"], payload)


# ── CLI ─────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-date", type=str, default=None)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    rd = date.fromisoformat(args.run_date) if args.run_date else None
    payload = run(run_date=rd, write=not args.no_write)
    summ = payload.get("universe_summary", {})
    print(
        f"[drift_characterization] run_date={payload['run_date']} "
        f"n_observations={payload.get('n_observations', 0)} "
        f"psi_median={summ.get('psi_median', 0):.3f} "
        f"psi_p95={summ.get('psi_p95', 0):.3f} "
        f"warnings={len(payload.get('warnings', []))}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())