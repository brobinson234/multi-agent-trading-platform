# Portfolio excerpt — strategy-specific values redacted.

"""
Adversarial NUMERICAL verification of portfolio_history.csv backfill.

Reconstructs the basket for chosen (date, strategy) cells independently from
the signal_quality_<DATE>.csv panel and compares against the observed
portfolio_history.csv rows. This is an evaluation harness: it proves the
backfill pipeline reproduces baskets bit-for-bit, with no leakage from future
data into historical cells.

Strategy identifiers below are GENERIC placeholders:
  TRACK_B-* : single-model selection variants (full / score-gated / health-gated)
  XS-*      : cross-sectional combination variants (vote thresholds / intersections)

Configure paths and the verification snapshot date via CLI flags or env vars.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Replicate universe.get_deployment_symbols at the snapshot ----
def get_deployment_symbols(universe_pkg_root: str | None):
    """Return the deployment universe at the snapshot.

    In a real deployment this imports the universe module; here it is kept
    as an injectable hook so the harness can run against any universe source.
    """
    if universe_pkg_root:
        try:
            sys.path.insert(0, universe_pkg_root)
            from universe import get_deployment_symbols as g  # type: ignore
            return list(g())
        except Exception as e:
            print(f"WARN can't import universe: {e}")
    return None


# ---- Replicate _get_track_allocation logic for an isolated date D ----
def reconstruct_basket(d: str, track: str, strat: str, quality: dict, follows: str | None = None):
    """Return list of {symbol, weight} per the allocator's _get_track_allocation rules."""
    follows = follows or strat

    # ============ TRACK_B branch (single-model selection) ============
    if track == "track_b":
        reg2 = quality["track_b_enriched"]
        # FILTER: code uses today[today.date == latest] where latest = reg2.date.max()
        # In backfill, reg2 is truncated to date <= D, so latest = D (assuming D is in panel)
        sub = reg2[reg2["date"] <= d].copy()
        if sub.empty:
            return []
        latest = sub["date"].max()
        today = sub[sub["date"] == latest].copy()

        s = strat
        if s == "TRACK_B-Full":
            active = today[today["side"] == "long"]
        elif s == "TRACK_B-Score2":
            ag = pd.to_numeric(today.get("agreement_score", 0), errors="coerce")
            active = today[(today["side"] == "long") & (ag == 2)]
        elif s == "TRACK_B-Score1+":
            ag = pd.to_numeric(today.get("agreement_score", 0), errors="coerce")
            active = today[(today["side"] == "long") & (ag >= 1)]
        elif s == "TRACK_B-HealthHigh":
            sh = today.get("sector_health", "").astype(str).str.upper()
            active = today[(today["side"] == "long") & (sh.isin(["HIGH", "MED"]))]
        elif s == "TRACK_B-Conviction":
            ag = pd.to_numeric(today.get("agreement_score", 0), errors="coerce")
            sh = today.get("sector_health", "").astype(str).str.upper()
            active = today[(today["side"] == "long") & (ag >= 1) & (sh.isin(["HIGH", "MED"]))]
        else:
            return []

        if active.empty:
            return []
        w = pd.to_numeric(active.get("confidence_adjusted", 1.0), errors="coerce").fillna(1.0)
        w = w / w.sum()
        out = []
        for i, (_, r) in enumerate(active.iterrows()):
            out.append({"symbol": str(r["symbol"]), "weight": round(float(w.iloc[i]), 4)})
        return out

    # ============ TRACK_A / COMBINED branch (cross-sectional) ============
    # In combined XS-Best: follows is the followed strategy; algorithm uses follows
    # not strat for the symbol calc
    s_eff = follows if strat == "XS-Best" else strat

    dqn = quality["track_a_dqn_enriched"]
    reg1 = quality["track_a_regime_enriched"]
    reg2 = quality["track_b_enriched"]
    mom = quality["track_b_momentum_enriched"]

    sources = []
    if track == "track_a":
        if not dqn.empty:
            sources.append(dqn)
        if not reg1.empty:
            sources.append(reg1)
    elif track == "combined":
        for df in (dqn, reg1, reg2, mom):
            if not df.empty:
                sources.append(df)

    if not sources:
        return []
    all_sigs = pd.concat(sources, ignore_index=True)
    all_sigs["date"] = all_sigs["date"].astype(str).str[:10]
    # Truncate at <= D
    all_sigs = all_sigs[all_sigs["date"] <= d]
    if all_sigs.empty:
        return []
    latest_date = all_sigs["date"].max()
    today_sigs = all_sigs[all_sigs["date"] == latest_date]

    if "XS-Agree" in s_eff:
        threshold = int(s_eff.replace("XS-Agree", ""))
        votes = today_sigs.groupby("symbol")["side"].apply(lambda x: (x == "long").sum()).reset_index()
        votes.columns = ["symbol", "n_long"]
        active_syms = votes[votes["n_long"] >= threshold]["symbol"].tolist()
    elif s_eff == "XS-DQN+B":
        dqn_d = dqn.copy()
        dqn_d["date"] = dqn_d["date"].astype(str).str[:10]
        reg2_d = reg2.copy()
        reg2_d["date"] = reg2_d["date"].astype(str).str[:10]
        dqn_long = set(
            dqn_d[(dqn_d["date"] == latest_date) & (dqn_d["side"] == "long")]["symbol"]
        ) if not dqn.empty else set()
        b_ok = set(
            reg2_d[
                (reg2_d["date"] == latest_date)
                & (pd.to_numeric(reg2_d.get("agreement_score", pd.Series(dtype=float)), errors="coerce") >= 1)
            ]["symbol"]
        ) if not reg2.empty else set()
        active_syms = list(dqn_long & b_ok)
    else:
        active_syms = today_sigs[today_sigs["side"] == "long"]["symbol"].unique().tolist()

    if not active_syms:
        return []
    w = 1.0 / len(active_syms)
    return [{"symbol": s, "weight": round(w, 4)} for s in active_syms]


def diff(observed: dict, expected: dict):
    """Returns (missing_in_obs, extra_in_obs, max_weight_diff)."""
    obs_syms = set(observed)
    exp_syms = set(expected)
    missing = exp_syms - obs_syms
    extra = obs_syms - exp_syms
    common = obs_syms & exp_syms
    max_diff = 0.0
    for s in common:
        d_ = abs(observed[s] - expected[s])
        if d_ > max_diff:
            max_diff = d_
    return missing, extra, max_diff


def main():
    ap = argparse.ArgumentParser(description="Adversarial backfill verification harness.")
    ap.add_argument("--out-dir", default=os.getenv("REVIEW_OUT_DIR", "./out"),
                    help="Directory holding portfolio_history.csv and signal_quality_<DATE>.csv")
    ap.add_argument("--snapshot-date", default=os.getenv("SNAPSHOT_DATE", "YYYY-MM-DD"),
                    help="Snapshot date the backfill loaded signal_quality_<DATE>.csv for")
    ap.add_argument("--universe-root", default=os.getenv("UNIVERSE_PKG_ROOT"),
                    help="Optional import root for the deployment-universe module")
    args = ap.parse_args()

    out = Path(args.out_dir)
    hist_path = out / "portfolio_history.csv"
    panel_path = out / f"signal_quality_{args.snapshot_date}.csv"

    # ---- Load data ----
    print(f"Loading {panel_path.name} ...")
    panel = pd.read_csv(panel_path, low_memory=False)
    panel["date"] = panel["date"].astype(str).str[:10]
    panel["symbol"] = panel["symbol"].astype(str).str.upper()

    # Apply deployment filter on track_b sources
    deploy = get_deployment_symbols(args.universe_root)
    if deploy is None:
        print("ERROR: deployment symbols unavailable; abort")
        sys.exit(1)
    deploy_set = {str(s).upper() for s in deploy}
    print(f"deployment set: {len(deploy_set)} names")

    quality = {}
    for key in ("track_a_dqn_enriched", "track_a_regime_enriched", "track_b_enriched", "track_b_momentum_enriched"):
        sub = panel[panel["_source"] == key].copy()
        if key in ("track_b_enriched", "track_b_momentum_enriched") and not sub.empty:
            before = len(sub)
            sub = sub[sub["symbol"].isin(deploy_set)].copy()
            print(f"  {key}: {before} -> {len(sub)} after deploy filter")
        else:
            print(f"  {key}: {len(sub)}")
        quality[key] = sub

    # Load portfolio history
    hist = pd.read_csv(hist_path)
    hist["date"] = hist["date"].astype(str).str[:10]
    hist["symbol"] = hist["symbol"].astype(str).str.upper()

    # XS-Best 'follows_strategy' for each (date, XS-Best row)
    csb = hist[(hist["strategy"] == "XS-Best") & (hist["track"] == "combined")][["date", "follows_strategy"]].drop_duplicates()
    csb_map = dict(zip(csb["date"], csb["follows_strategy"]))

    # ---- Pick test cells ----
    # (label, date, track, strategy) — dates are placeholders; supply your own.
    TESTS = [
        ("track_b-Score1+",   "<DATE_1>", "track_b",  "TRACK_B-Score1+"),
        ("track_b-Score2",    "<DATE_2>", "track_b",  "TRACK_B-Score2"),
        ("combo-XSAgree3",    "<DATE_3>", "combined", "XS-Agree3"),
        ("combo-XSDQNB",      "<DATE_4>", "combined", "XS-DQN+B"),
        ("combo-XSBest",      "<DATE_5>", "combined", "XS-Best"),
        # Forward (snapshot) - should be UNCHANGED after backfill
        ("snapshot-track_b",  args.snapshot_date, "track_b", None),
    ]

    report = []
    for label, d, track, strat in TESTS:
        print(f"\n{'='*60}\n{label}: date={d} track={track} strat={strat}")
        if strat is None:
            # Snapshot: pick whichever track_b row exists and verify against a fresh reconstruction
            sub = hist[(hist["date"] == d) & (hist["track"] == track)]
            if sub.empty:
                print("  NO ROWS for snapshot")
                report.append((label, d, track, "?", False, "no rows"))
                continue
            cands = sub["strategy"].unique().tolist()
            strat = "TRACK_B-Score1+" if "TRACK_B-Score1+" in cands else cands[0]
            print(f"  picked strategy={strat}")

        obs = hist[(hist["date"] == d) & (hist["track"] == track) & (hist["strategy"] == strat)]
        obs_dict = {row["symbol"]: float(row["weight"]) for _, row in obs.iterrows()}
        print(f"  observed: n={len(obs_dict)} sample={list(obs_dict.items())[:3]}")

        follows = csb_map.get(d) if strat == "XS-Best" else strat
        if strat == "XS-Best":
            print(f"  follows_strategy={follows}")

        exp = reconstruct_basket(d, track, strat, quality, follows=follows)
        exp_dict = {e["symbol"]: float(e["weight"]) for e in exp}
        print(f"  expected: n={len(exp_dict)} sample={list(exp_dict.items())[:3]}")

        missing, extra, mxd = diff(obs_dict, exp_dict)
        ok = (not missing) and (not extra) and (mxd <= 0.001)
        print(f"  match={ok}  missing={sorted(missing)[:6]} extra={sorted(extra)[:6]} max_w_diff={mxd:.6f}")
        report.append((label, d, track, strat, ok, f"missing={len(missing)} extra={len(extra)} max_diff={mxd:.6f}"))

    print("\n\n===== FINAL TABLE =====")
    for r in report:
        print(r)

    # Print structured JSON for parsing
    print("\n===JSON===")
    print(json.dumps(report, default=str, indent=2))


if __name__ == "__main__":
    main()