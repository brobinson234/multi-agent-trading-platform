# Portfolio excerpt — strategy-specific values redacted.
"""Team Director — LLM-driven synthesis of the evaluation + strategy teams.

The Director is the *first* LLM-driven agent in this hierarchy. The four
evaluation-team workers and the strategy-team aggregator are deterministic
(structured JSON). The Director's job is to synthesize their JSONs into a
short, citation-anchored markdown report a human can read in five minutes.

# Hard constraints (research phase)
1. **Descriptive only.** The Director never recommends interventions, never
   says "retrain" or "rebalance" or "increase X". It can describe what is
   observed and pose research questions, nothing more. See
   project_goals.md non-goals.
2. **Citations required.** Every quantitative claim must reference a
   specific worker JSON finding by symbol/feature/config (e.g. "<SYMBOL> general
   top-down-avoidance 0.82 with confidence 0.73 [behavior_profile]"). Bare
   claims with no source get rejected by the human reviewer.
3. **Anchor to goals.** Each section references at least one entry from
   project_goals.md.
4. **Confidence-weighted.** If a worker JSON includes a `confidence` field,
   the Director must downweight findings below 0.5 — either drop them or
   explicitly footnote "low confidence (n=...)".
5. **Cross-team correlation.** Look for findings that appear in both teams
   (e.g. Strategy Team's active strategy switching while Behavior Profile
   flags a regime change in the underlying universe).

# Inputs (loaded by run(); no agent tool use needed)
- algo3/project_goals.md (the anchor doc)
- algo3/approach_inventory.json
- algo3/reports/weekly/{run_date}/behavior_profile.json
- algo3/reports/weekly/{run_date}/training_comparison.json
- algo3/reports/weekly/{run_date}/drift_characterization.json
- algo3/reports/weekly/{run_date}/longevity_characterization.json
- algo3/reports/weekly/{run_date}/strategy_summary.json
- algo3/reports/weekly/{run_date}/execution_lag.json
- algo3/analysis/behavior_profile_deep_dive/cohort_analysis.md
- algo3/analysis/cadence_horizon/cadence_analysis.md
- algo3/analysis/selector_stability/selector_stability.md
- algo3/analysis/integrity_audit/out/INTEGRITY_REVIEW.md (executive summary excerpt)
- algo3/analysis/integrity_audit/out/horizon_comparison_with_benchmark.md (top rows)
- algo3/analysis/integrity_audit/out/per_symbol_costs.csv (top 10 rows)
- algo3/analysis/integrity_audit/out/honest_performance.csv (headline row)

# Output
algo3/reports/weekly/{run_date}/director_synthesis.md

# Why no tool use
The Director is a synthesis layer. All facts are in the worker JSONs that
have already passed through the deterministic agents. Giving it tools to
read more raw data would invite it to redo the workers' jobs — which the
brief explicitly warns against. The condensed-summary pre-processor below
keeps the prompt size reasonable.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

from algo3 import eval_team_config as cfg
from algo3.agents.base_agent import BaseAgent
from algo3.agents.evaluation_team.shared.json_io import safe_read


SYSTEM_PROMPT = """You are the Team Director of an algorithmic-trading evaluation system in its RESEARCH / CHARACTERIZATION phase.

Your job: synthesize the structured payload blocks from the evaluation team (behavior_profile, training_comparison, drift_characterization, longevity_characterization), strategy team (strategy_team), execution-lag worker (execution_lag), the inversion-collection tracker (inversion_collection), the standalone recent_analyses bundle, and the post-audit integrity_audit excerpts into a short markdown report a researcher will read in five minutes on Monday morning.

# HARD CONSTRAINTS — violations make your output unusable
1. DESCRIPTIVE ONLY. Do not recommend interventions. Do not write "retrain", "rebalance", "increase exposure to", "you should", or similar prescriptive language. You may pose research questions but never imperatives.

2. PAYLOAD-ONLY GROUNDING. This is the most important rule.
   - Every numeric value you cite must appear in THIS turn — either in a worker JSON block (behavior_profile, training_comparison, drift_characterization, longevity_characterization, strategy_team, execution_lag, inversion_collection), in a `recent_analyses.<key>.excerpt` block, or in the `integrity_audit.<key>.excerpt` block.
   - The `recent_analyses` block contains this month's standalone research artifacts (cohort_analysis, cadence_analysis, selector_stability). Numbers and findings inside their excerpts are payload-anchored and citeable.
   - You may NOT cite filenames, strategy names, symbols, or schemas that aren't in the payload or analyses. If a strategy or symbol doesn't appear in the JSON or the analyses I gave you, do not name it.
   - Self-check before citing: open the JSON object or analysis excerpt in your head, navigate to the key/fragment you claim to read, and confirm the value matches. If it doesn't match exactly, drop the claim. Approximate citations are forbidden.
   - This rule exists because LLMs hallucinate plausible-sounding domain numbers. The human reviewer cannot distinguish hallucinated values from real ones at first glance, and a hallucinated finding wastes more time than no finding.

3. CITE EVERY QUANTITATIVE CLAIM with a payload-anchored tag. Format examples:
   [behavior_profile: <SYMBOL> general up_capture=0.18]
   [drift: universe_summary psi_p95=14.0]
   [longevity: half_life_median_days=63.4]
   [strategy_team: tracks.track_a.selected_strategy=track-A]
   [strategy_team: signal_quality.track_b_health_HIGH_accuracy_1d=0.234]
   [analysis: selector_stability: '10 switches in 66 days']
   [analysis: cadence_analysis: 'strategies flip their winning cadence between halves']
   The tag must be specific enough that the human can grep the JSON or excerpt for the value.

4. ANCHOR TO project_goals.md. Each major section references at least one entry from the goals doc.

5. CONFIDENCE-WEIGHTED. If a worker finding has confidence < 0.5, either drop it OR footnote "low confidence (n=X)". Do not present low-confidence findings as if they were robust.

6. The system is in the RESEARCH/CHARACTERIZATION phase. Drift PSI values are expected to be high; do not treat them as alerts. Longevity half-lives are baseline data, not retraining triggers.

# OUTPUT STRUCTURE (markdown, in this exact order)
## Headline
One sentence that the user could read on a phone notification preview. The single most useful finding of the week.

## Synthesis vs. project goals
One short paragraph per PRIMARY GOAL listed in project_goals.md (there are 5). For each goal: where do this week's worker outputs put us relative to that goal, citing specific findings.

When discussing Goal 1, 2, or 3, reference the `strategy_team.weekly_returns` block if it indicates a meaningful gap between live-active and best-live (>= 1pp gap). Format example: "Synthesis live-active combined-track returned +1.42% while best-live combined-track variant returned +3.38% [strategy_team: weekly_returns.live_active_vs_best_gap_pct.combined=1.96]".

When discussing Goal 1/2/3 also surface, when present in the `integrity_audit` block:
- (a) Alpha-vs-benchmark at each strategy's best horizon (from horizon_comparison_with_benchmark excerpt or honest_performance excerpt). Cite using the format `[integrity_audit: horizon_comparison_with_benchmark: '<fragment>']` or `[integrity_audit: honest_performance: '<fragment>']`.
- (b) Horizon-edge (daily vs weekly cumret) when |edge| >= 10pp. Frame as descriptive observation about which strategies are daily-edge vs weekly-edge.

When discussing observation-only strategies, reference BOTH `strategy_team.observation_only_strategies.track_b` AND `strategy_team.observation_only_strategies.combined`. The observation-only combined-track variant is observation-only per the integrity-audit selector-stability finding — do not present it as live-active. Some track-B strategies are structurally excluded from selection per the production fix documented in the integrity review.

## Per-model behavior summary
3-6 bullets surfacing notable Behavior Profile findings. Prefer high-confidence findings. For each, give the symbol/kind, the metric, the value, and one sentence of interpretation. Group by theme if natural (defensive cluster, offensive cluster, recently-added with low confidence).

## Training comparison
1-3 bullets on the training_comparison output. If only one production config exists, say so plainly — that's the current state.

## Baseline accumulation status
Drift + Longevity in 2-3 bullets each. Report what's accumulating, what the universe-level distribution looks like, and how many weeks of data are needed to enter the monitoring phase (per project_goals.md phase-transition criteria).

## Execution lag status (research observation only)
One short paragraph if the `execution_lag` payload is present (not `absent: true`). Cite:
- `lag_cost_bps` vs the `assumed_slippage_bps_per_side` (use `ratio_real_to_assumed` if helpful) AND `pragmatic_slippage_bps_per_side` when present (use `ratio_real_to_pragmatic`). The pragmatic working assumption is the pragmatic anchor per the integrity audit; the aggregate figure is tail-dominated.
- Tail-vs-normal split: cite `lag_cost_bps_normal_window` vs `lag_cost_bps_tail` (and `n_fills_normal_window` vs `n_fills_tail`) when present, to distinguish typical execution cost from tail outliers.
- Buy vs sell median drift from `buy_vs_sell_drift`.
- 1-2 entries from `top_offenders_by_dollar_cost`, citing `bps_per_side` when present. Tail-name offenders carry materially higher per-side drag.
Always frame as observation, not action. Do NOT write "we should reduce trading frequency", "switch venues", or any other prescriptive wording — that violates the descriptive-only constraint. If the payload is absent, write a single sentence saying so and move on.

## Cross-team correlations
Findings that appear in BOTH the evaluation team and the strategy team. If none, say so.

## Recent research surfaced (analyses outside worker pipeline)
3-5 bullets surfacing findings from the `recent_analyses` block — research the human did this month, outside the worker pipeline. For each: reference the analysis key, give the headline finding in one sentence with a quoted fragment, and if it intersects a worker output (e.g., selector_stability vs strategy_team.tracks.combined.active_strategy), note the intersection.

Citation format: `[analysis: <key>: '<short quoted fragment from excerpt>']`. Examples:
- `[analysis: selector_stability: '10 switches in 66 days']`
- `[analysis: cadence_analysis: 'strategies flip their winning cadence between halves']`
- `[analysis: cohort_analysis: 'defensive models structurally dead-weight in synthesis']`

If `recent_analyses.<key>.absent` is true, skip that analysis — do not invent findings. If all three are absent, write a single sentence "no recent analyses in scope" and move on.

## Inversion collection status (track-B health-gate diagnostic)
Report on the `inversion_collection` payload following these rules:

ABSENT-HANDLING (most important):
- If `inversion_collection.deployment_proposal.absent` is true OR the field is missing entirely, state plainly "no deployment proposal logged yet". Do NOT cite stability% or churn — those numbers do not exist.
- If `inversion_collection.inversion_log.absent` is true OR the field is missing entirely, state plainly "no inversion log entries yet". Do NOT cite spread values.
- It is acceptable for one of the two sub-sections to be absent while the other has data; treat them independently.

WHEN DATA IS PRESENT:
- Report `stability_vs_current_pct` from deployment_proposal (e.g., 75% means 45 of 60 names kept under rolling-Sharpe reranking).
- Report the trailing 4-run trajectory of `deploy_60_spread_pct` and `full_172_spread_pct` from inversion_log (negative = inversion present).
- Surface trend direction ONLY if 3+ runs exist; with 1-2 runs state that explicitly and do not infer a trend.
- Flag week-over-week churn from deployment_proposal.wow_churn if present.

CITATION:
- Cite payload field paths exactly: [inversion_collection: deployment_proposal.stability_vs_current_pct=75.0] or [inversion_collection: inversion_log.trajectory_last_4_runs[-1].deploy_60_spread_pct=-1.50].
- If a field's value is null/None in the payload, do not invent a number for it.

## Integrity-audit caveats
A short section (2-4 bullets) surfacing post-audit data-quality caveats that affect interpretation of the numbers above. Source from the `integrity_audit` block when present (gate on `integrity_audit.stale != true`). Required citations:
1. Price-source mix hit counts if present in upstream payloads (e.g. `behavior_profile.price_source_provenance`, `longevity_characterization.price_source_policy`, or `integrity_audit.executive_summary` excerpts). Cite as `[integrity_audit: <field>]`.
2. Horizon-edge dispersion (daily vs weekly) when present in the integrity_audit excerpts. Cite as `[integrity_audit: horizon_comparison_with_benchmark: '<fragment>']`.
3. The cost-model assumption used in the upstream weekly-return numbers (`strategy_team.weekly_returns.cost_model`, `strategy_team.data_provenance.cost_model_bps_per_side_assumption`) and any `caveats` strings. Cite as `[integrity_audit: cost_model]` or `[strategy_team: weekly_returns.cost_model=...]`.
If `integrity_audit.stale == true` write a single sentence noting the audit excerpts are stale (>30 days old) and skip the bullets.
If the `integrity_audit` block is absent entirely write a single sentence "no integrity audit excerpts in scope" and move on. Do not invent audit findings.

## Research questions for next week
3-5 questions worth investigating. Phrased as questions, not directives.

# STYLE
- Markdown. No emojis. Short sentences. No bullet padding.
- Citation tags are inline, not footnotes.
- Numbers carry units / context (rates as %, days as d, sharpe as s).
- 600 words or fewer."""


def _condense_behavior_profile(bp: dict | None) -> dict:
    if not bp:
        return {"absent": True}
    return {
        "n_profiles":         bp.get("n_profiles"),
        "universe_summary":   bp.get("universe_summary"),
        # Surface top 10 highest-confidence interesting profiles (mix of high/low rates)
        "spotlight_profiles": _spotlight(bp.get("per_symbol", []), n=10),
        # Integrity-audit fields. Carries data-source provenance so the Director
        # can cite how trustworthy each profile's underlying prices are.
        "price_source_provenance":      bp.get("price_source_provenance"),
        "audit_provenance":             bp.get("audit_provenance"),
        # Watchlist of symbols flagged by the integrity review (some were
        # severely affected pre-fix; others are in the cost tail).
        "in_integrity_review_watchlist": bp.get("in_integrity_review_watchlist"),
    }


def _spotlight(profiles: list[dict], n: int) -> list[dict]:
    """Pick high-confidence profiles that have notable rates, both directions."""
    high_conf = [p for p in profiles if (p.get("confidence") or 0) >= 0.5]
    if not high_conf:
        return []

    def _interesting(p):
        up = (p.get("top_up_capture")     or {}).get("rate") or 0
        dn = (p.get("top_down_avoidance") or {}).get("rate") or 0
        # "Interesting" = extreme in either direction
        return max(abs(up - 0.5), abs(dn - 0.5))

    high_conf.sort(key=_interesting, reverse=True)
    out = []
    for p in high_conf[:n]:
        out.append({
            "symbol":           p.get("symbol"),
            "model_kind":       p.get("model_kind"),
            "history_days":     p.get("window_days_actual"),
            "top_n_used":       p.get("top_n_used"),
            "confidence":       p.get("confidence"),
            "top_up_capture":   (p.get("top_up_capture")    or {}).get("rate"),
            "top_down_avoidance": (p.get("top_down_avoidance") or {}).get("rate"),
            "trade_frequency_per_month": p.get("trade_frequency_per_month"),
            "regime_performance":        p.get("regime_performance"),
            # Integrity-audit provenance per profile — surfaces when this profile's
            # underlying price data is risky (>50% infer_csv) or symbol is in the watchlist.
            "data_quality_flag":         p.get("data_quality_flag"),
            "price_source_breakdown":    p.get("price_source_breakdown"),
        })
    return out


def _condense_drift(d: dict | None) -> dict:
    if not d:
        return {"absent": True}
    return {
        "n_observations":  d.get("n_observations"),
        "mode":            d.get("mode"),
        "universe_summary": d.get("universe_summary"),
        # Integrity-audit fields. The Sharpe-delta leg uses the inference-CSV
        # price column flagged as unreliable on a fraction of cells.
        "integrity_audit_ref": d.get("integrity_audit_ref"),
        # Per-symbol drift in detail is too much; spotlight largest only
        "spotlight": [
            {
                "symbol":         o["symbol"],
                "weeks_since":    o["weeks_of_data_since_training"],
                "feature_psi_max": max(
                    ((f.get("psi") or 0) for f in o.get("feature_observations", [])
                     if "psi" in f),
                    default=None,
                ),
                "realized_vs_training_sharpe_delta": (o.get("realized_vs_training_sharpe") or {}).get("delta"),
                # Forward integrity provenance so the Director can de-prioritize
                # Sharpe deltas computed against suspect prices.
                "price_source":      (o.get("realized_vs_training_sharpe") or {}).get("price_source"),
                "n_outliers_dropped": (o.get("realized_vs_training_sharpe") or {}).get("n_outliers_dropped"),
                "sharpe_delta_warning": o.get("sharpe_delta_warning"),
            }
            for o in (d.get("observations") or [])[:10]
        ],
    }


def _condense_longevity(l: dict | None) -> dict:
    if not l:
        return {"absent": True}
    return {
        "n_observations":    l.get("n_observations"),
        "rolling_window_days": l.get("rolling_window_days"),
        "checkpoints_days":  l.get("checkpoints_days"),
        "universe_summary":  l.get("universe_summary"),
        # Integrity-audit fields. The system prompt cites
        # longevity_characterization.price_source_policy directly.
        "schema_version":          l.get("schema_version"),
        "price_source_policy":     l.get("price_source_policy"),
        "data_quality_caveat":     l.get("data_quality_caveat"),
        "cost_model_note":         l.get("cost_model_note"),
        "integrity_review_anchor": l.get("integrity_review_anchor"),
    }


def _condense_training(t: dict | None) -> dict:
    if not t:
        return {"absent": True}
    return {
        "n_experiments_scanned":  t.get("n_experiments_scanned"),
        "n_configs_observed":     t.get("n_configs_observed"),
        "per_config":             [
            {k: v for k, v in c.items() if k != "symbols"}
            for c in (t.get("per_config") or [])
        ],
        "pairwise_comparisons":   t.get("pairwise_comparisons"),
        "winning_patterns":       t.get("winning_patterns"),
    }


def _condense_strategy(s: dict | None) -> dict:
    if not s:
        return {"absent": True}
    # Forward the full weekly_returns block (carries new cost_model, price_source_priority,
    # caveats fields when upstream aggregator publishes them; gracefully absent otherwise).
    return {
        "tracks":               s.get("tracks"),
        "n_synthesis_names":    s.get("n_synthesis_names"),
        "known_issues":         s.get("known_issues"),
        # Full weekly_returns block — small (~3-5KB) and load-bearing for goal-1/2/3 citations.
        # When upstream populates them, this carries cost_model, price_source_priority, caveats.
        "weekly_returns":               s.get("weekly_returns"),
        # Carries .track_b (existing) AND .combined (e.g. the observation-only
        # combined-track variant per the integrity audit).
        "observation_only_strategies":  s.get("observation_only_strategies"),
        # Restored: signal_quality carries the track-B inversion finding (e.g.
        # track_b_health_HIGH_accuracy_1d) that the Director cites directly.
        "signal_quality":               s.get("signal_quality"),
        # Additive fields from the upstream aggregator's integrity-audit pass.
        # All gracefully default to None if the upstream hasn't published them yet.
        "best_per_track_caveat":        s.get("best_per_track_caveat"),
        "data_provenance":              s.get("data_provenance"),
    }


def _condense_execution_lag(el: dict | None) -> dict:
    if el is None or el.get("absent"):
        return {"absent": True}
    lag_minutes = el.get("lag_minutes") or {}
    adverse = el.get("adverse_drift_pct") or {}
    return {
        "n_fills":                       el.get("n_fills"),
        "date_range":                    el.get("date_range"),
        "median_lag_minutes":            lag_minutes.get("median"),
        "median_adverse_drift_pct":      adverse.get("median"),
        "buy_vs_sell_drift": {
            "buy_median":  adverse.get("buy_median"),
            "sell_median": adverse.get("sell_median"),
        },
        "total_dollar_cost_usd":         el.get("total_dollar_cost_usd"),
        "lag_cost_bps":                  el.get("lag_cost_bps"),
        "assumed_slippage_bps_per_side": el.get("assumed_slippage_bps_per_side"),
        "ratio_real_to_assumed":         el.get("ratio_real_to_assumed"),
        "top_offenders_by_dollar_cost":  el.get("top_offenders_by_dollar_cost"),
        # Integrity-audit fields. Pragmatic anchor + tail-vs-normal decomposition
        # + per-offender bps_per_side so the LLM can cite the tail-dominated
        # framing. All gracefully default to None.
        "pragmatic_slippage_bps_per_side": el.get("pragmatic_slippage_bps_per_side"),
        "ratio_real_to_pragmatic":         el.get("ratio_real_to_pragmatic"),
        "aggregate_is_tail_dominated":     el.get("aggregate_is_tail_dominated"),
        "lag_cost_bps_normal_window":      el.get("lag_cost_bps_normal_window"),
        "lag_cost_bps_tail":               el.get("lag_cost_bps_tail"),
        "n_fills_normal_window":           el.get("n_fills_normal_window"),
        "n_fills_tail":                    el.get("n_fills_tail"),
        "tail_lag_minutes_threshold":      el.get("tail_lag_minutes_threshold"),
        "audit_reference":                 el.get("audit_reference"),
        "per_symbol_audit_csv":            el.get("per_symbol_audit_csv"),
    }


def _condense_inversion_collection() -> dict:
    """Load the most recent N entries from the track-B-inversion long-term trackers
    (deployment proposals + inversion log) so the Director can reference
    week-over-week trends in its synthesis.

    Read-only. Both sources are append-only artifacts written by
    algo3/runners/weekly_review.py on each Sunday cycle.
    """
    import csv
    from pathlib import Path as _P

    inv_root = cfg.THIS_DIR / "analysis" / "algo2_inversion"
    out: dict = {"deployment_proposal": {"absent": True},
                 "inversion_log":       {"absent": True}}

    # Weekly deployment proposal: read most-recent + count churn vs prior
    prop_dir = inv_root / "weekly_proposals"
    if prop_dir.exists():
        files = sorted(prop_dir.glob("proposal_*.json"))
        if files:
            try:
                latest_payload = json.loads(files[-1].read_text())
                diff = latest_payload.get("diff_vs_current", {}) or {}
                churn = latest_payload.get("churn_vs_last_proposal") or {}
                out["deployment_proposal"] = {
                    "latest_run_date":      latest_payload.get("run_date"),
                    "n_candidates_scored":  latest_payload.get("n_candidates_scored"),
                    "stability_vs_current_pct": diff.get("stability_pct"),
                    "n_added_vs_current":   diff.get("n_added"),
                    "n_removed_vs_current": diff.get("n_removed"),
                    "top_added_vs_current": (diff.get("added_vs_current") or [])[:8],
                    "top_removed_vs_current": (diff.get("removed_vs_current") or [])[:8],
                    "wow_churn":            {
                        "added":   (churn.get("added_vs_last_week")   or [])[:8],
                        "removed": (churn.get("removed_vs_last_week") or [])[:8],
                        "kept":    churn.get("kept_vs_last_week"),
                    } if churn else None,
                    "n_proposals_logged":   len(files),
                }
            except Exception as e:
                out["deployment_proposal"] = {"absent": True, "error": str(e)}

    # Inversion log: read CSV, surface trailing 4 weekly snapshots' spread
    log_csv = inv_root / "inversion_log.csv"
    if log_csv.exists():
        try:
            with log_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            spread_rows = [r for r in rows if r.get("tier") == "_SPREAD"]
            spread_rows.sort(key=lambda r: r.get("run_date", ""))
            recent_dates = sorted({r["run_date"] for r in spread_rows})[-4:]
            trajectory = []
            for d in recent_dates:
                day = [r for r in spread_rows if r["run_date"] == d]
                entry = {"run_date": d}
                for r in day:
                    u = r.get("universe", "?")
                    try:
                        entry[f"{u}_spread_pct"] = float(r["mean_pct"]) if r.get("mean_pct") else None
                    except (TypeError, ValueError):
                        entry[f"{u}_spread_pct"] = None
                trajectory.append(entry)
            out["inversion_log"] = {
                "n_entries":  len(spread_rows),
                "trajectory_last_4_runs": trajectory,
                "note": ("spread = mean fwd_1d on (score>=1, HIGH/MED) longs MINUS "
                          "mean fwd_1d on (score>=1, LOW/CROWDED) longs. Negative = "
                          "inversion present (LOW/CROWDED outperforming the textbook "
                          "'good' tiers)."),
            }
        except Exception as e:
            out["inversion_log"] = {"absent": True, "error": str(e)}

    return out


def _load_recent_analyses() -> dict:
    """Load this month's standalone research artifacts so the Director can
    surface their findings alongside the worker JSONs.

    These markdown analyses live under algo3/analysis/ and are produced
    outside the weekly worker pipeline. They contain findings (regime-flip,
    selector instability, cohort dead-weight) that the workers do not surface.

    Each file's first ~4000 chars is included — covers executive summary plus
    headline sections in all current analyses. The Director cites by name and
    short fragment, not by line number.
    """
    ANALYSES = [
        ("cohort_analysis",
         "Behavior Profile Deep-Dive — Cohort Analysis of track-A Asymmetry",
         cfg.THIS_DIR / "analysis" / "behavior_profile_deep_dive" / "cohort_analysis.md"),
        ("cadence_analysis",
         "Cadence-Horizon Analysis — 1d / 3d / 5d holding-period cumret",
         cfg.THIS_DIR / "analysis" / "cadence_horizon" / "cadence_analysis.md"),
        ("selector_stability",
         "Selector-Stability Backtest — combined-track switching",
         cfg.THIS_DIR / "analysis" / "selector_stability" / "selector_stability.md"),
    ]
    out: dict = {}
    for key, label, path in ANALYSES:
        if not path.exists():
            out[key] = {"absent": True, "expected_path": str(path)}
            continue
        try:
            text = path.read_text(encoding="utf-8")
            excerpt = text[:4000]
            if len(text) > 4000:
                excerpt += f"\n\n[... truncated; full file is {len(text)} chars]"
            out[key] = {
                "label":   label,
                "path":    str(path.relative_to(cfg.REPO_ROOT)),
                "excerpt": excerpt,
            }
        except Exception as e:
            out[key] = {"absent": True, "error": str(e), "expected_path": str(path)}
    return out


def _load_integrity_audit() -> dict:
    """Load CONDENSED excerpts from algo3/analysis/integrity_audit/out/ so the
    Director can reference post-audit data-quality caveats in its synthesis.

    Strict token budget: aim for <= 4K tokens total across all excerpts. Each
    source contributes only its headline rows / executive summary, NOT the
    full review. The Director cites by file key + short fragment;
    full files remain on disk for the human reviewer.

    Mtime-gate: if the most recent file is > 30 days old (run_date proxy via
    file mtime), the returned block carries `stale: true` so the Director's
    prompt can flag staleness rather than silently leak old numbers.

    All files are read-best-effort: missing files produce {absent: true,
    expected_path: <path>} rather than raising.
    """
    import csv as _csv
    import time as _time
    from pathlib import Path as _P

    out: dict = {}

    audit_root = cfg.THIS_DIR / "analysis" / "integrity_audit" / "out"
    if not audit_root.exists():
        return {"absent": True, "expected_path": str(audit_root)}

    # Tracks the freshest mtime across all loaded files; the Director uses this
    # to set the top-level `stale` flag (> 30 days old).
    newest_mtime: float = 0.0

    # ── 1) Executive summary table from the integrity review ──────────────
    #
    # We grab the first ~6K chars which reliably covers the executive summary
    # table and the highest-level findings in the current review. We do NOT
    # ship the full file — that would blow the token budget.
    review_md = audit_root / "INTEGRITY_REVIEW.md"
    if review_md.exists():
        try:
            text = review_md.read_text(encoding="utf-8")
            excerpt = text[:6000]
            if len(text) > 6000:
                excerpt += f"\n\n[... truncated; full file is {len(text)} chars]"
            out["executive_summary"] = {
                "label":   "INTEGRITY_REVIEW — executive summary excerpt",
                "path":    str(review_md.relative_to(cfg.REPO_ROOT)),
                "excerpt": excerpt,
            }
            newest_mtime = max(newest_mtime, review_md.stat().st_mtime)
        except Exception as e:
            out["executive_summary"] = {"absent": True, "error": str(e),
                                        "expected_path": str(review_md)}
    else:
        out["executive_summary"] = {"absent": True, "expected_path": str(review_md)}

    # ── 2) Top rows of horizon_comparison_with_benchmark.md ───────────────
    horizon_md = audit_root / "horizon_comparison_with_benchmark.md"
    if horizon_md.exists():
        try:
            text = horizon_md.read_text(encoding="utf-8")
            # First ~3500 chars covers header + summary table in the current file.
            excerpt = text[:3500]
            if len(text) > 3500:
                excerpt += f"\n\n[... truncated; full file is {len(text)} chars]"
            out["horizon_comparison_with_benchmark"] = {
                "label":   "Horizon comparison vs benchmark — best-horizon table",
                "path":    str(horizon_md.relative_to(cfg.REPO_ROOT)),
                "excerpt": excerpt,
            }
            newest_mtime = max(newest_mtime, horizon_md.stat().st_mtime)
        except Exception as e:
            out["horizon_comparison_with_benchmark"] = {"absent": True, "error": str(e),
                                                  "expected_path": str(horizon_md)}
    else:
        out["horizon_comparison_with_benchmark"] = {"absent": True,
                                              "expected_path": str(horizon_md)}

    # ── 3) Top 10 rows of per_symbol_costs.csv ────────────────────────────
    costs_csv = audit_root / "per_symbol_costs.csv"
    if costs_csv.exists():
        try:
            with costs_csv.open("r", encoding="utf-8") as f:
                reader = _csv.DictReader(f)
                header = reader.fieldnames or []
                rows = []
                for i, row in enumerate(reader):
                    if i >= 10:
                        break
                    rows.append(row)
            out["per_symbol_costs_top10"] = {
                "label":   "Per-symbol execution-cost ranking (top 10 by drag)",
                "path":    str(costs_csv.relative_to(cfg.REPO_ROOT)),
                "header":  header,
                "rows":    rows,
            }
            newest_mtime = max(newest_mtime, costs_csv.stat().st_mtime)
        except Exception as e:
            out["per_symbol_costs_top10"] = {"absent": True, "error": str(e),
                                             "expected_path": str(costs_csv)}
    else:
        out["per_symbol_costs_top10"] = {"absent": True,
                                         "expected_path": str(costs_csv)}

    # ── 4) Headline row of honest_performance.csv ─────────────────────────
    honest_csv = audit_root / "honest_performance.csv"
    if honest_csv.exists():
        try:
            with honest_csv.open("r", encoding="utf-8") as f:
                reader = _csv.DictReader(f)
                header = reader.fieldnames or []
                rows = []
                for i, row in enumerate(reader):
                    if i >= 12:  # keep ~12 rows: one per live-selectable + benchmark + a couple of refs
                        break
                    rows.append(row)
            out["honest_performance"] = {
                "label":   "Honest performance (audit-corrected per-strategy table)",
                "path":    str(honest_csv.relative_to(cfg.REPO_ROOT)),
                "header":  header,
                "rows":    rows,
            }
            newest_mtime = max(newest_mtime, honest_csv.stat().st_mtime)
        except Exception as e:
            out["honest_performance"] = {"absent": True, "error": str(e),
                                         "expected_path": str(honest_csv)}
    else:
        out["honest_performance"] = {"absent": True,
                                     "expected_path": str(honest_csv)}

    # ── 5) Mtime gate: flag stale if newest excerpt is > 30 days old ──────
    if newest_mtime > 0.0:
        age_days = (_time.time() - newest_mtime) / 86400.0
        out["newest_excerpt_age_days"] = round(age_days, 1)
        out["stale"] = age_days > 30.0
    else:
        # No files loaded at all — stale flag is unset; downstream sees absent files.
        out["stale"] = False

    return out


def _build_prompt(run_date: date) -> str:
    rd_dir = cfg.WEEKLY_REPORTS_DIR / run_date.isoformat()

    bp = safe_read(rd_dir / cfg.OUTPUT_FILES["behavior_profile"])
    tc = safe_read(rd_dir / cfg.OUTPUT_FILES["training_comparison"])
    dr = safe_read(rd_dir / cfg.OUTPUT_FILES["drift_characterization"])
    lo = safe_read(rd_dir / cfg.OUTPUT_FILES["longevity_characterization"])
    st = safe_read(rd_dir / cfg.OUTPUT_FILES["strategy_team"])
    # execution_lag is a newer worker; defensively default the filename so the
    # Director still loads cleanly if cfg.OUTPUT_FILES hasn't been updated yet.
    el_path = rd_dir / cfg.OUTPUT_FILES.get("execution_lag", "execution_lag.json")
    el = safe_read(el_path)

    goals_md = cfg.PROJECT_GOALS_MD.read_text(encoding="utf-8") if cfg.PROJECT_GOALS_MD.exists() else "(missing)"
    approach = safe_read(cfg.APPROACH_INVENTORY_JSON) or {}

    payload = {
        "run_date":                 run_date.isoformat(),
        "phase":                    cfg.PHASE,
        "phase_note":               cfg.PHASE_NOTE,
        "behavior_profile":         _condense_behavior_profile(bp),
        "training_comparison":      _condense_training(tc),
        "drift_characterization":   _condense_drift(dr),
        "longevity_characterization": _condense_longevity(lo),
        "strategy_team":            _condense_strategy(st),
        "execution_lag":            _condense_execution_lag(el),
        "inversion_collection":     _condense_inversion_collection(),
        "recent_analyses":          _load_recent_analyses(),
        # Post-audit data-quality excerpts (token-budgeted; mtime-gated for staleness).
        "integrity_audit":          _load_integrity_audit(),
        "approach_inventory":       approach,
    }

    return (
        f"# project_goals.md (anchor doc — read in full)\n\n{goals_md}\n\n"
        f"# Worker outputs (this week, condensed)\n\n"
        f"```json\n{json.dumps(payload, indent=2, default=str)}\n```\n\n"
        f"Produce the director_synthesis.md per the system instructions. "
        f"600 words or fewer. Cite every quantitative claim with [worker: detail]."
    )


class Director(BaseAgent):
    SYSTEM = SYSTEM_PROMPT
    TOOLS = []  # No tools — pure synthesis from pre-loaded payload

    def synthesize(self, run_date: date) -> str:
        prompt = _build_prompt(run_date)
        return self._run(prompt, verbose=False)


# ── Public entry point ─────────────────────────────────────────────────────
def run(run_date: date | None = None, write: bool = True) -> str:
    rd = run_date or date.today()
    director = Director()
    text = director.synthesize(rd)

    if write:
        out_dir = cfg.WEEKLY_REPORTS_DIR / rd.isoformat()
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / cfg.OUTPUT_FILES["director"]
        out.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-date", type=str, default=None)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--print", action="store_true",
                    help="Echo the markdown to stdout")
    args = ap.parse_args(argv)
    rd = date.fromisoformat(args.run_date) if args.run_date else None
    text = run(run_date=rd, write=not args.no_write)
    print(f"[director] run_date={(rd or date.today()).isoformat()} wrote {len(text)} chars")
    if args.print:
        print("\n----- director_synthesis.md -----\n")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
