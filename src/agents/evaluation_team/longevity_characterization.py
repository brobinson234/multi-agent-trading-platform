# Portfolio excerpt — strategy-specific values redacted.
"""Longevity Characterization Agent — measure decay, do NOT recommend retraining.

Per project_goals.md: this agent collects post-training performance trajectories
so retraining cadence can eventually be set on evidence. The agent itself
does not say "retrain X" — that is explicitly out of scope in research phase.

# What it measures
For each track-A model, at each checkpoint in
eval_team_config.LONGEVITY_CHECKPOINTS_DAYS = [7, 14, 30, 60, 90]:
    rolling 20-day Sharpe of priority-resolved inference-time prices
    (tier-1 > tier-2 > infer_csv > close) on long signals,
    ending at training_date + checkpoint.

Per an internal integrity review, the legacy raw infer_csv `price` column was
off by more than the tolerance in a fraction of older cells, so all returns are
now built from the shared priority-resolved loader and capped at |ret| > 0.5
(rejected, not clipped, to avoid hidden bias). Half-life estimates from this
revision differ from prior runs — schema_version=2 flags this break.

Then fits a simple exponential decay:
    Sharpe(t) = Sharpe(0) * exp(-t / half_life)
and reports half_life if the fit converges and a sufficient number of
checkpoints have data; otherwise reports half_life=None.

# Scope (v1)
track-A general models only. Defensive ("bear") variants could be added; the
live system flips between general and defensive by regime state, so defensive
performance is harder to attribute calendar-time post-training. Defer.

# Scope expansion (planned)
track-B regime model: same checkpoint structure, but the regime model has no
`sig` — need to map predicted label to a position state first. Documented for
later.

# Phase discipline
Descriptive only. "Median half-life across the universe is N days" — yes.
"Retrain models with half-life < X" — no.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from algo3 import eval_team_config as cfg
from algo3.agents.evaluation_team.shared.artifact_reader import (
    load_algo1_dqn_inferences, load_training_manifest, discover_dqn_symbols,
)
from algo3.agents.evaluation_team.shared.json_io import safe_write

# Optional shared priority-resolved price loader. Graceful fallback if the
# helper has not yet been added to artifact_reader.py (in which case we use
# raw infer_csv `price` and tag every row as price_source='infer_csv').
try:
    from algo3.agents.evaluation_team.shared.artifact_reader import (
        load_priority_resolved_prices as _load_priority_resolved_prices,
    )
except ImportError:  # pragma: no cover - graceful degradation
    _load_priority_resolved_prices = None

try:
    from algo3.agents.evaluation_team.shared.artifact_reader import (
        INTEGRITY_REVIEW_PATH as _INTEGRITY_REVIEW_PATH,
    )
except ImportError:  # pragma: no cover - graceful degradation
    _INTEGRITY_REVIEW_PATH = "analysis/integrity_audit/out/INTEGRITY_REVIEW.md"

# Outlier rejection threshold for single-day pct_change. >50% daily moves are
# treated as price-data artefacts and rejected (not clipped) so they don't bias
# the Sharpe estimate.
_RET_OUTLIER_ABS_THRESHOLD = 0.5

# Default price-source tag when no priority loader is available.
_DEFAULT_PRICE_SOURCE = "infer_csv"


# ── Sharpe at checkpoint ────────────────────────────────────────────────────
def _checkpoint_sharpe(df_sym_general: pd.DataFrame,
                        training_date: date,
                        checkpoint_day: int,
                        rolling: int) -> tuple[float | None, int]:
    """20-day rolling Sharpe ending at training_date + checkpoint_day.

    Returns (sharpe, n_outliers_rejected). `sharpe` is None when not enough
    inference history exists at the checkpoint. Single-day pct_changes with
    |ret| > _RET_OUTLIER_ABS_THRESHOLD are rejected (not clipped, per the
    integrity review) and counted.
    """
    cutoff = training_date + timedelta(days=checkpoint_day)
    start  = cutoff - timedelta(days=rolling * 2)  # liberal calendar buffer
    sub = df_sym_general[
        (df_sym_general["date_bar"] >= start) & (df_sym_general["date_bar"] <= cutoff)
    ].copy()
    if len(sub) < rolling:
        return None, 0
    sub = sub.sort_values("date_bar")
    # Prefer the priority-resolved price column if upstream supplied it;
    # otherwise fall back to the raw infer_csv `price`.
    if "price_resolved" in sub.columns:
        sub["_px"] = pd.to_numeric(sub["price_resolved"], errors="coerce")
    else:
        sub["_px"] = pd.to_numeric(sub.get("price"), errors="coerce")
    sub = sub.dropna(subset=["_px"]).drop_duplicates(subset=["date_bar"], keep="last")
    rets_all = sub["_px"].pct_change().dropna()
    # Reject (don't clip) single-day moves with |ret| > threshold so they
    # don't bias the Sharpe estimate. Count rejections per checkpoint.
    mask_outlier = rets_all.abs() > _RET_OUTLIER_ABS_THRESHOLD
    n_outliers = int(mask_outlier.sum())
    rets = rets_all[~mask_outlier].tail(rolling)
    if len(rets) < rolling // 2 or rets.std() == 0:
        return None, n_outliers
    return float(rets.mean() / rets.std() * np.sqrt(252)), n_outliers


# ── Exponential decay fit ───────────────────────────────────────────────────
def _fit_exp_decay(points: list[tuple[int, float]]) -> dict:
    """Fit Sharpe(t) = S0 * exp(-t / tau). Returns {half_life, s0, fit_quality}.

    Uses log-linear regression on positive Sharpe points; if Sharpe goes
    negative the model has crossed zero, which breaks the exp form. In that
    case half_life is reported as None and `note` explains.
    """
    pos = [(t, s) for t, s in points if s is not None and s > 0]
    if len(pos) < 3:
        return {"half_life_days": None, "s0_implied": None,
                 "r_squared": None, "note": "insufficient positive checkpoints"}
    xs = np.array([t for t, _ in pos], dtype=float)
    ys = np.log(np.array([s for _, s in pos], dtype=float))
    # OLS: ys = log(s0) - (1/tau) * xs
    slope, intercept = np.polyfit(xs, ys, 1)
    if slope >= 0:
        return {"half_life_days": None, "s0_implied": float(np.exp(intercept)),
                 "r_squared": None, "note": "Sharpe not decaying (slope >= 0)"}
    tau = -1.0 / slope
    half_life = float(tau * np.log(2))
    # R^2
    yhat = slope * xs + intercept
    ss_res = float(np.sum((ys - yhat) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return {"half_life_days": half_life,
             "s0_implied": float(np.exp(intercept)),
             "r_squared": r2,
             "note": None}


# ── Per-model ──────────────────────────────────────────────────────────────
def _profile_one(symbol: str, training_date_str: str,
                  df_infer: pd.DataFrame, run_date: date) -> dict | None:
    training_date = date.fromisoformat(training_date_str)
    if training_date > run_date:
        return None

    df_sym = df_infer[
        (df_infer["symbol"] == symbol)
        & (df_infer.get("model_kind", "").astype(str).str.lower() == "general")
    ].copy()
    if df_sym.empty:
        return None
    df_sym["date_bar"] = pd.to_datetime(df_sym["date_bar"], errors="coerce").dt.date
    df_sym = df_sym.dropna(subset=["date_bar"])

    # Resolve a priority-resolved price column. If the shared loader is
    # available, left-merge its (date, symbol) -> (price_resolved, price_source)
    # mapping; otherwise tag every row with the raw infer_csv `price` and
    # price_source='infer_csv'.
    if _load_priority_resolved_prices is not None and not df_sym.empty:
        try:
            history_start = min(df_sym["date_bar"])
            history_end   = max(df_sym["date_bar"])
            pr = _load_priority_resolved_prices(
                symbols=[symbol], start=history_start, end=history_end,
            )
        except Exception:
            pr = None
        if pr is not None and not pr.empty:
            pr = pr.copy()
            if "date" in pr.columns:
                pr["date_bar"] = pd.to_datetime(pr["date"], errors="coerce").dt.date
            keep_cols = [c for c in ("date_bar", "symbol", "price_resolved", "price_source")
                         if c in pr.columns]
            join_keys = [c for c in ("date_bar", "symbol") if c in pr.columns]
            if join_keys and "price_resolved" in pr.columns:
                df_sym = df_sym.merge(
                    pr[keep_cols], on=join_keys,
                    how="left", suffixes=("", "_pr"),
                )

    # Prefer price_resolved; fall back to raw infer_csv `price`.
    if "price_resolved" not in df_sym.columns:
        df_sym["price_resolved"] = pd.to_numeric(df_sym.get("price"), errors="coerce")
    else:
        df_sym["price_resolved"] = pd.to_numeric(df_sym["price_resolved"], errors="coerce")
        # Where the resolved column is null, fall back to infer_csv price.
        if "price" in df_sym.columns:
            raw_px = pd.to_numeric(df_sym["price"], errors="coerce")
            df_sym["price_resolved"] = df_sym["price_resolved"].fillna(raw_px)

    if "price_source" not in df_sym.columns:
        df_sym["price_source"] = _DEFAULT_PRICE_SOURCE
    else:
        df_sym["price_source"] = df_sym["price_source"].fillna(_DEFAULT_PRICE_SOURCE)

    df_sym = df_sym.dropna(subset=["price_resolved"])
    if df_sym.empty:
        return None

    # Price-source breakdown over the history actually used.
    src_counts = df_sym["price_source"].astype(str).value_counts().to_dict()
    price_source_breakdown = {str(k): int(v) for k, v in src_counts.items()}
    total_rows = int(sum(price_source_breakdown.values()))
    infer_csv_share = (
        float(price_source_breakdown.get("infer_csv", 0)) / total_rows
        if total_rows > 0 else 0.0
    )

    checkpoints: list[dict] = []
    points: list[tuple[int, float]] = []
    for d in cfg.LONGEVITY_CHECKPOINTS_DAYS:
        cutoff = training_date + timedelta(days=d)
        if cutoff > run_date:
            checkpoints.append({"checkpoint_day": d, "sharpe": None,
                                "ret_outliers_capped": 0,
                                "note": "not yet reached"})
            continue
        sh, n_out = _checkpoint_sharpe(df_sym, training_date, d, cfg.LONGEVITY_ROLLING_WINDOW)
        checkpoints.append({"checkpoint_day": d, "sharpe": sh,
                            "ret_outliers_capped": int(n_out)})
        if sh is not None:
            points.append((d, sh))

    fit = _fit_exp_decay(points)

    days_since = (run_date - training_date).days
    return {
        "symbol":          symbol,
        "model_kind":      "general",
        "training_date":   training_date_str,
        "days_since_training": days_since,
        "checkpoints":     checkpoints,
        "decay_fit":       fit,
        "confidence":      cfg.confidence_from_n(len([p for p in points])),
        "price_source_breakdown": price_source_breakdown,
        "ret_outliers_capped":    int(sum(c.get("ret_outliers_capped", 0)
                                          for c in checkpoints)),
        "infer_csv_share":        infer_csv_share,
    }


# ── Public entry point ─────────────────────────────────────────────────────
def run(run_date: date | None = None, write: bool = True) -> dict:
    rd = run_date or date.today()

    manifest = load_training_manifest()
    if not manifest:
        # Fallback: use mtime of each general model file
        symbols = discover_dqn_symbols()
        training_dates: dict[str, str] = {}
        from algo3 import eval_team_config as _cfg
        for sym in symbols:
            p = _cfg.ALGO1_MODELS_DIR / f"dqn_sy_{sym}.pt"
            if p.exists():
                training_dates[sym] = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).astimezone().date().isoformat()
    else:
        training_dates = {e["symbol"]: e["training_date_proxy"] for e in manifest["entries"]}

    df_infer = load_algo1_dqn_inferences(start=rd - timedelta(days=400), end=rd)

    observations: list[dict] = []
    warnings: list[str] = []
    if df_infer is None or df_infer.empty:
        warnings.append("no track-A model inference history available")
    else:
        df_infer["model_kind"] = df_infer["model_kind"].astype(str).str.lower()
        df_infer["date_bar"] = pd.to_datetime(df_infer["date_bar"], errors="coerce").dt.date
        df_infer = df_infer.dropna(subset=["date_bar"])

        for sym, td_str in training_dates.items():
            try:
                prof = _profile_one(sym, td_str, df_infer, rd)
                if prof is not None:
                    observations.append(prof)
            except Exception as e:
                warnings.append(f"{sym}: {type(e).__name__}: {e}")

    payload = {
        "agent":     "longevity_characterization",
        "run_date":  rd.isoformat(),
        "phase":     cfg.PHASE,
        "scope":     "track_a_model",
        "mode":      "decay_curve_collection",
        "mode_note": "Decay curves and half-life estimates only. NOT a retraining recommendation. Half-life distributions feed phase-transition criteria in project_goals.md.",
        "rolling_window_days": cfg.LONGEVITY_ROLLING_WINDOW,
        "checkpoints_days":    cfg.LONGEVITY_CHECKPOINTS_DAYS,
        "n_observations":      len(observations),
        "observations":        observations,
        "universe_summary":    _universe_summary(observations),
        "warnings":            warnings,
        "schema_version":      2,
        "price_source_policy": (
            "Priority: tier-1 > tier-2 > infer_csv > close. "
            "See the integrity review."
        ),
        "data_quality_caveat": (
            "Older infer_csv `price` values were off by more than the tolerance "
            "in a fraction of cells (per the integrity review). Observations with "
            "infer_csv_share > 0.5 are flagged half_life_unreliable_due_to_price_quality. "
            "All half-life numbers differ from schema_version=1 outputs — bump intended."
        ),
        "cost_model_note": (
            "Half-life is fit on gross priority-resolved returns. For net-of-cost "
            "performance citations, see analysis/integrity_audit/out/honest_performance.csv."
        ),
        "integrity_review_anchor": str(_INTEGRITY_REVIEW_PATH),
        "generated_at":        datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if write:
        _write(payload, rd)
    return payload


def _universe_summary(observations: list[dict]) -> dict:
    half_lives = [o["decay_fit"]["half_life_days"] for o in observations
                  if o["decay_fit"]["half_life_days"] is not None]
    s0s        = [o["decay_fit"]["s0_implied"]    for o in observations
                  if o["decay_fit"]["s0_implied"]    is not None]
    n_no_fit   = sum(1 for o in observations if o["decay_fit"]["half_life_days"] is None)

    def _pct(arr, q):
        return float(np.percentile(arr, q)) if arr else None

    # Pull infer_csv_share per symbol so the ranking can flag observations
    # whose half-life estimate depends on >50% infer_csv-tier prices.
    _share_by_sym = {
        o["symbol"]: float(o.get("infer_csv_share", 0.0) or 0.0)
        for o in observations
    }

    fit_pairs = [(o["symbol"], o["decay_fit"]["half_life_days"]) for o in observations
                 if o["decay_fit"]["half_life_days"] is not None]
    fastest = sorted(fit_pairs, key=lambda t: t[1])[:5]
    slowest = sorted(fit_pairs, key=lambda t: t[1], reverse=True)[:5]

    def _annotate(pairs):
        out = []
        for s, h in pairs:
            share = _share_by_sym.get(s, 0.0)
            out.append({
                "symbol": s,
                "half_life_days": h,
                "infer_csv_share": share,
                "half_life_unreliable_due_to_price_quality": bool(share > 0.5),
            })
        return out

    return {
        "n_with_half_life":      len(half_lives),
        "n_without_half_life":   n_no_fit,
        "half_life_median_days": _pct(half_lives, 50),
        "half_life_p25_days":    _pct(half_lives, 25),
        "half_life_p75_days":    _pct(half_lives, 75),
        "s0_median":             _pct(s0s, 50),
        "fastest_decay":         _annotate(fastest),
        "slowest_decay":         _annotate(slowest),
    }


def _write(payload: dict, rd: date) -> Path:
    out_dir = cfg.WEEKLY_REPORTS_DIR / rd.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    return safe_write(out_dir / cfg.OUTPUT_FILES["longevity_characterization"], payload)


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
        f"[longevity] run_date={payload['run_date']} "
        f"n_obs={payload.get('n_observations', 0)} "
        f"with_half_life={summ.get('n_with_half_life', 0)} "
        f"median_half_life_days={summ.get('half_life_median_days')} "
        f"warnings={len(payload.get('warnings', []))}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
