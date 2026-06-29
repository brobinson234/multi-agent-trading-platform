"""
tier_check.py — single-day deployment-universe resolver clean-tier share.

Used by (a) the daily-report heartbeat line and (b) the orchestrator's
tier-regression WARN. Operates ONLY on the cells the cycle actually processed
(deployment symbols × this cycle's date) — NO calendar iteration, so it does
not inherit the weekend-inclusion bug in
algo3/analysis/integrity_audit/tools/tier_coverage.py.

MUST be called AFTER the price-panel refresh, so a fresh InferencePriceResolver
sees today's snap_mid (ingested from cycle_snapshots/start_<date>.csv into
price_panel.csv by algo3.prices.historical_extraction.run).

Never raises — returns (0.0, {}, 0) on any internal failure so callers set policy.

Usage:
    python -m algo3.ops.tier_check 2026-06-13
"""
from __future__ import annotations

import sys

CLEAN_TIERS = ("snap_mid", "alpaca_backfill")


def deployment_clean_tier(cycle_date) -> tuple[float, dict, int]:
    """Return (clean_pct, per_tier_counts, n_cells) for the deployment universe
    on `cycle_date`. clean = snap_mid + alpaca_backfill share."""
    try:
        from algo3.prices.inference_resolver import InferencePriceResolver
        from algo2.universe import get_deployment_symbols

        d = str(cycle_date)[:10]
        syms = [s.upper() for s in get_deployment_symbols()]
        if not syms:
            return 0.0, {}, 0

        resolver = InferencePriceResolver()   # fresh load — picks up today's panel
        counts: dict[str, int] = {}
        for s in syms:
            try:
                _price, tier = resolver.resolve_with_source(s, d)
            except Exception:
                tier = "missing"
            counts[tier] = counts.get(tier, 0) + 1

        n = sum(counts.values())
        if n == 0:
            return 0.0, counts, 0
        clean = sum(counts.get(t, 0) for t in CLEAN_TIERS)
        return round(clean / n * 100.0, 1), counts, n
    except Exception as e:  # noqa: BLE001 — must never raise into the cycle
        print(f"[tier_check] WARNING: clean-tier computation failed: {e}", file=sys.stderr)
        return 0.0, {}, 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg is None:
        from datetime import date
        arg = date.today().isoformat()
    pct, counts, n = deployment_clean_tier(arg)
    print(f"deployment clean-tier {arg}: {pct}%  (n={n})  tiers={counts}")