# Portfolio excerpt — strategy-specific values redacted.

"""
Adversarial NUMERICAL verification of a realized-execution simulator.

For 3 (selector, cost, date) cells, independently:
  - Build the basket on day D and the prior day from portfolio_history.csv
  - Compute turnover_L1 = sum |target - drifted_prev|
  - Compute cost = bps * turnover * 1e-4
  - Compute the simulator's daily_return formula on rotation day:
        rotation: gross = sum w_target_i * (P_D / P_prev - 1), daily = gross - cost
        non-rot : drift_only = sum w_prev_i * (P_D / P_prev - 1) renormalized
  - Compare against the simulator's output_timeseries CSV

Plus 2 rotation spot-checks: verify sold/bought = basket delta
Plus cross-validation: combined cumret vs strategy_pnl_latest.csv compounded

Strategy identifiers are GENERIC placeholders (XS-* = cross-sectional variants).
The bps figures are EXAMPLE cost assumptions, not production-calibrated values.
Configure paths via CLI flags or env vars.
"""
from __future__ import annotations
import argparse
import os
import sys
import json
import pandas as pd


def coerce_date(s):
    return pd.to_datetime(s, errors="coerce").dt.strftime("%Y-%m-%d")


def main():
    ap = argparse.ArgumentParser(description="Adversarial simulator verification harness.")
    ap.add_argument("--hist", default=os.getenv("HIST_PATH", "./out/portfolio_history.csv"))
    ap.add_argument("--daily-cache", default=os.getenv("DAILY_CACHE", "./daily_cache"))
    ap.add_argument("--sim-out", default=os.getenv("SIM_OUT", "./realized_execution/out"))
    ap.add_argument("--strat-pnl", default=os.getenv("STRAT_PNL_LATEST", "./out/strategy_pnl_latest.csv"))
    args = ap.parse_args()

    HIST_PATH = args.hist
    DAILY_CACHE = args.daily_cache
    SIM_OUT = args.sim_out
    STRAT_PNL_LATEST = args.strat_pnl

    # Non-trading / skip dates (holidays, data gaps). Supply your own.
    SKIP_DATES: set[str] = set()

    print("Loading portfolio_history ...")
    hist = pd.read_csv(HIST_PATH)
    hist["date"] = coerce_date(hist["date"])
    hist = hist.dropna(subset=["date", "track", "strategy", "symbol"]).copy()
    hist = hist[~hist["date"].isin(SKIP_DATES)].copy()
    hist["is_active"] = pd.to_numeric(hist.get("is_active", 0), errors="coerce").fillna(0).astype(int)
    hist["weight"] = pd.to_numeric(hist["weight"], errors="coerce").fillna(0.0)
    print(f"  {len(hist)} rows over {hist['date'].nunique()} dates")

    _close_cache = {}

    def get_close(sym, date):
        if sym not in _close_cache:
            p = os.path.join(DAILY_CACHE, f"{sym}_daily.csv")
            if not os.path.exists(p):
                _close_cache[sym] = None
                return None
            df = pd.read_csv(p, usecols=["date", "close_last"])
            df["date"] = coerce_date(df["date"])
            df = df.dropna(subset=["date", "close_last"]).sort_values("date")
            s = pd.Series(df["close_last"].values, index=df["date"].values, dtype=float)
            s = s[~s.index.duplicated(keep="last")]
            _close_cache[sym] = s
        s = _close_cache[sym]
        if s is None:
            return None
        if date in s.index:
            return float(s.loc[date])
        prior = s.loc[s.index < date]
        if len(prior) == 0:
            return None
        return float(prior.iloc[-1])

    def rows_to_basket(rows):
        if rows.empty:
            return {}
        agg = rows.groupby("symbol", as_index=True)["weight"].sum()
        agg = agg[agg > 0.0]
        return {sym: float(w) for sym, w in sorted(agg.items())}

    def resolve(date, selector):
        day = hist[hist["date"] == date]
        if selector == "synthesis":
            rows = day[(day["track"] == "_synthesis") & (day["strategy"] == "_synthesis")]
            return rows_to_basket(rows)
        if selector == "xs_best":
            cs = day[(day["track"] == "combined") & (day["strategy"] == "XS-Best")]
            if cs.empty:
                return {}, None
            follows = cs["follows_strategy"].dropna().unique().tolist()
            follows = [f for f in follows if f and f != "XS-Best"]
            if not follows:
                return {}, None
            sub = follows[0]
            sub_rows = day[(day["track"] == "combined") & (day["strategy"] == sub)]
            return rows_to_basket(sub_rows), sub
        if selector == "active_combined":
            rows = day[(day["track"] == "combined") & (day["is_active"] == 1)]
            rows = rows[rows["strategy"] != "XS-Best"]
            strat = rows["strategy"].iloc[0] if not rows.empty else None
            return rows_to_basket(rows), strat
        raise ValueError(selector)

    def drift_basket(prev_basket, prev_date, today):
        """Return (drifted_basket, drift_only_return) per the simulator's _drift_basket."""
        if not prev_basket:
            return {}, 0.0
        invested = sum(prev_basket.values())
        if invested <= 0:
            return {}, 0.0
        weighted_ret = 0.0
        new_values = {}
        for sym, w in prev_basket.items():
            p0 = get_close(sym, prev_date)
            p1 = get_close(sym, today)
            if p0 is None or p1 is None or p0 == 0.0:
                r = 0.0
            else:
                r = p1 / p0 - 1.0
            weighted_ret += w * r
            new_values[sym] = w * (1.0 + r)
        new_inv = sum(new_values.values())
        if new_inv <= 0:
            return {}, weighted_ret
        scale = invested / new_inv
        return {s: v * scale for s, v in new_values.items()}, weighted_ret

    def basket_ret_cc(basket, prev_date, today):
        if not basket:
            return 0.0
        total = 0.0
        for sym, w in basket.items():
            p0 = get_close(sym, prev_date)
            p1 = get_close(sym, today)
            if p0 is None or p1 is None or p0 == 0.0:
                continue
            total += w * (p1 / p0 - 1.0)
        return total

    def l1_turnover(target, drifted):
        keys = sorted(set(target) | set(drifted))
        return float(sum(abs(target.get(k, 0.0) - drifted.get(k, 0.0)) for k in keys))

    # Build the set of trading dates the simulator used
    trading_dates = sorted(set(hist["date"]) - SKIP_DATES)

    def prev_trading(d):
        earlier = [x for x in trading_dates if x < d]
        return earlier[-1] if earlier else None

    # ---- TEST CELL A: synthesis @ EXAMPLE bps ----
    print("\n=== A: synthesis @ example bps ===")
    syn_dates = sorted(hist[(hist["track"] == "_synthesis") & (hist["strategy"] == "_synthesis")]["date"].unique())
    print(f"  synthesis active dates: first={syn_dates[0] if syn_dates else None}, last={syn_dates[-1] if syn_dates else None}, count={len(syn_dates)}")
    candidate_a = syn_dates[len(syn_dates) // 2] if syn_dates else None
    print(f"  picked date: {candidate_a}")

    bps_a = 20.0  # EXAMPLE cost assumption (bps)
    ts_a = pd.read_csv(os.path.join(SIM_OUT, "synthesis_meas_timeseries.csv"))
    ts_a["date"] = ts_a["date"].astype(str).str[:10]
    sim_row_a = ts_a[ts_a["date"] == candidate_a].iloc[0].to_dict() if not ts_a[ts_a["date"] == candidate_a].empty else None
    print(f"  sim row: {sim_row_a}")

    target_a = resolve(candidate_a, "synthesis")
    pd_a = prev_trading(candidate_a)
    prev_basket_a = resolve(pd_a, "synthesis") if pd_a else {}
    drifted_a, drift_ret_a = drift_basket(prev_basket_a, pd_a, candidate_a) if pd_a else ({}, 0.0)
    turn_a = l1_turnover(target_a, drifted_a)
    rotation_a = turn_a > 1e-9
    gross_a = basket_ret_cc(target_a, pd_a, candidate_a) if (pd_a and rotation_a) else None
    cost_a = (bps_a / 10000.0) * turn_a if rotation_a else 0.0
    expected_dr_a = (gross_a - cost_a) if rotation_a else drift_ret_a
    print(f"  prev_date={pd_a} prev_basket_n={len(prev_basket_a)} target_n={len(target_a)}")
    print(f"  turnover_L1={turn_a:.6f}  rotation={rotation_a}")
    print(f"  gross_return={gross_a}  cost={cost_a:.8f}  drift_only={drift_ret_a:.8f}")
    print(f"  expected daily_return={expected_dr_a:.8f}")
    print(f"  sim daily_return    ={sim_row_a['daily_return'] if sim_row_a else None}")
    diff_a = abs(expected_dr_a - float(sim_row_a["daily_return"])) if sim_row_a else None
    print(f"  |diff|={diff_a}")

    # ---- TEST CELL B: xs_best @ 0 bps following XS-Agree2 ----
    print("\n=== B: xs_best @ 0 bps where follows=XS-Agree2 ===")
    csb = hist[(hist["track"] == "combined") & (hist["strategy"] == "XS-Best")][["date", "follows_strategy"]].drop_duplicates()
    csb_a2 = csb[csb["follows_strategy"] == "XS-Agree2"]["date"].tolist()
    print(f"  dates where XS-Best follows XS-Agree2: {len(csb_a2)}, sample={csb_a2[:5]}")
    candidate_b = csb_a2[len(csb_a2) // 2] if csb_a2 else None
    print(f"  picked date: {candidate_b}")

    bps_b = 0.0
    ts_b = pd.read_csv(os.path.join(SIM_OUT, "xs_best_gross_timeseries.csv"))
    ts_b["date"] = ts_b["date"].astype(str).str[:10]
    sim_row_b = ts_b[ts_b["date"] == candidate_b].iloc[0].to_dict() if not ts_b[ts_b["date"] == candidate_b].empty else None
    print(f"  sim row: {sim_row_b}")

    target_b, sub_b = resolve(candidate_b, "xs_best")
    pd_b = prev_trading(candidate_b)
    prev_basket_b_tup = resolve(pd_b, "xs_best") if pd_b else ({}, None)
    prev_basket_b = prev_basket_b_tup[0]
    drifted_b, drift_ret_b = drift_basket(prev_basket_b, pd_b, candidate_b) if pd_b else ({}, 0.0)
    turn_b = l1_turnover(target_b, drifted_b)
    rotation_b = turn_b > 1e-9
    gross_b = basket_ret_cc(target_b, pd_b, candidate_b) if (pd_b and rotation_b) else None
    cost_b = (bps_b / 10000.0) * turn_b if rotation_b else 0.0
    expected_dr_b = (gross_b - cost_b) if rotation_b else drift_ret_b
    print(f"  follows_strategy(today)={sub_b}, follows(prev)={prev_basket_b_tup[1]}")
    print(f"  prev_date={pd_b} prev_basket_n={len(prev_basket_b)} target_n={len(target_b)}")
    print(f"  turnover_L1={turn_b:.6f}  rotation={rotation_b}")
    print(f"  gross_return={gross_b}  cost={cost_b:.8f}  drift_only={drift_ret_b:.8f}")
    print(f"  expected daily_return={expected_dr_b:.8f}")
    print(f"  sim daily_return    ={sim_row_b['daily_return'] if sim_row_b else None}")
    diff_b = abs(expected_dr_b - float(sim_row_b["daily_return"])) if sim_row_b else None
    print(f"  |diff|={diff_b}")

    # ---- TEST CELL C: active_combined @ example bps when active strat = XS-DQN+B ----
    print("\n=== C: active_combined @ example bps where active strat = XS-DQN+B ===")
    ac = hist[(hist["track"] == "combined") & (hist["is_active"] == 1) & (hist["strategy"] == "XS-DQN+B")]
    ac_dates = sorted(ac["date"].unique())
    print(f"  active XS-DQN+B dates: {len(ac_dates)}, sample={ac_dates[:5]}")
    candidate_c = ac_dates[len(ac_dates) // 2] if ac_dates else None
    print(f"  picked date: {candidate_c}")

    bps_c = 2.0  # EXAMPLE cost assumption (bps)
    ts_c = pd.read_csv(os.path.join(SIM_OUT, "active_combined_2bps_timeseries.csv"))
    ts_c["date"] = ts_c["date"].astype(str).str[:10]
    sim_row_c = ts_c[ts_c["date"] == candidate_c].iloc[0].to_dict() if not ts_c[ts_c["date"] == candidate_c].empty else None
    print(f"  sim row: {sim_row_c}")

    target_c_tup = resolve(candidate_c, "active_combined")
    target_c, strat_c = target_c_tup
    pd_c = prev_trading(candidate_c)
    prev_basket_c_tup = resolve(pd_c, "active_combined") if pd_c else ({}, None)
    prev_basket_c = prev_basket_c_tup[0]
    drifted_c, drift_ret_c = drift_basket(prev_basket_c, pd_c, candidate_c) if pd_c else ({}, 0.0)
    turn_c = l1_turnover(target_c, drifted_c)
    rotation_c = turn_c > 1e-9
    gross_c = basket_ret_cc(target_c, pd_c, candidate_c) if (pd_c and rotation_c) else None
    cost_c = (bps_c / 10000.0) * turn_c if rotation_c else 0.0
    expected_dr_c = (gross_c - cost_c) if rotation_c else drift_ret_c
    print(f"  strat(today)={strat_c}, strat(prev)={prev_basket_c_tup[1]}")
    print(f"  prev_date={pd_c} prev_basket_n={len(prev_basket_c)} target_n={len(target_c)}")
    print(f"  turnover_L1={turn_c:.6f}  rotation={rotation_c}")
    print(f"  gross_return={gross_c}  cost={cost_c:.8f}  drift_only={drift_ret_c:.8f}")
    print(f"  expected daily_return={expected_dr_c:.8f}")
    print(f"  sim daily_return    ={sim_row_c['daily_return'] if sim_row_c else None}")
    diff_c = abs(expected_dr_c - float(sim_row_c["daily_return"])) if sim_row_c else None
    print(f"  |diff|={diff_c}")

    # ---- ROTATION SPOT-CHECKS ----
    print("\n=== ROTATION SPOT-CHECKS ===")
    rot = pd.read_csv(os.path.join(SIM_OUT, "active_combined_2bps_rotations.csv"))
    rot["date"] = rot["date"].astype(str).str[:10]
    print(f"  active_combined rotations.csv shape: {rot.shape}")
    rot_dates = rot["date"].tolist()
    spot_dates = [rot_dates[5], rot_dates[len(rot_dates) // 2]] if len(rot_dates) >= 6 else rot_dates[:2]
    print(f"  spot dates: {spot_dates}")
    spot_results = []
    for sd in spot_dates:
        row = rot[rot["date"] == sd].iloc[0]
        sold_obs = set([x for x in str(row["sold_symbols"]).split("|") if x and x != "nan"])
        bought_obs = set([x for x in str(row["bought_symbols"]).split("|") if x and x != "nan"])
        tgt, _ = resolve(sd, "active_combined")
        pdp = prev_trading(sd)
        prv, _ = resolve(pdp, "active_combined") if pdp else ({}, None)
        sold_exp = set(prv.keys()) - set(tgt.keys())
        bought_exp = set(tgt.keys()) - set(prv.keys())
        sold_match = sold_obs == sold_exp
        bought_match = bought_obs == bought_exp
        print(f"  {sd}: sold_obs={sold_obs} sold_exp={sold_exp} match={sold_match}")
        print(f"  {sd}: bought_obs={bought_obs} bought_exp={bought_exp} match={bought_match}")
        spot_results.append((sd, sold_match, bought_match))

    # ---- CROSS-VALIDATION: active_combined cumret vs strategy_pnl compounded ----
    print("\n=== CROSS-VALIDATION ===")
    pnl = pd.read_csv(STRAT_PNL_LATEST)
    pnl["date"] = coerce_date(pnl["date"])
    pnl_combined = pnl[pnl["track"] == "combined"].copy()
    print(f"  pnl combined rows: {len(pnl_combined)}, cols: {list(pnl_combined.columns)[:10]}")

    active_seq = hist[(hist["track"] == "combined") & (hist["is_active"] == 1) & (hist["strategy"] != "XS-Best")][["date", "strategy"]].drop_duplicates()
    active_seq = active_seq.sort_values("date")
    print(f"  active combined sequence: {len(active_seq)} rows, sample:")
    print(active_seq.head(5).to_string(index=False))

    pnl_combined["date"] = pnl_combined["date"].astype(str).str[:10]
    pnl_combined["strategy"] = pnl_combined["strategy"].astype(str)
    merge_seq = active_seq.merge(pnl_combined[["date", "strategy", "daily_return"]], on=["date", "strategy"], how="left")
    merge_seq = merge_seq.dropna(subset=["daily_return"])
    print(f"  merge_seq rows: {len(merge_seq)}")

    prod = 1.0
    for _, r in merge_seq.iterrows():
        prod *= (1.0 + float(r["daily_return"]))
    pnl_cumret = prod - 1.0
    print(f"  strategy_pnl compounded cumret = {pnl_cumret:.6f}")

    sim_cumret_2bps = float(ts_c["portfolio_value"].iloc[-1]) - 1.0
    print(f"  sim active_combined cumret = {sim_cumret_2bps:.6f}")
    print(f"  diff = {abs(pnl_cumret - sim_cumret_2bps):.6f}  (within 5pp = 0.05? {abs(pnl_cumret - sim_cumret_2bps) < 0.05})")

    # ---- FINAL JSON ----
    result = {
        "A_synthesis": {
            "date": candidate_a,
            "turnover_L1": turn_a,
            "expected_daily_return": expected_dr_a,
            "sim_daily_return": float(sim_row_a["daily_return"]) if sim_row_a else None,
            "abs_diff": diff_a,
            "rotation": rotation_a,
            "n_target": len(target_a),
            "n_prev": len(prev_basket_a),
            "cost": cost_a,
        },
        "B_xs_best_0bps_XSAgree2": {
            "date": candidate_b,
            "turnover_L1": turn_b,
            "expected_daily_return": expected_dr_b,
            "sim_daily_return": float(sim_row_b["daily_return"]) if sim_row_b else None,
            "abs_diff": diff_b,
            "rotation": rotation_b,
            "follows_today": sub_b,
            "n_target": len(target_b),
            "n_prev": len(prev_basket_b),
            "cost": cost_b,
        },
        "C_active_combined_XSDQNB": {
            "date": candidate_c,
            "turnover_L1": turn_c,
            "expected_daily_return": expected_dr_c,
            "sim_daily_return": float(sim_row_c["daily_return"]) if sim_row_c else None,
            "abs_diff": diff_c,
            "rotation": rotation_c,
            "strat_today": strat_c,
            "n_target": len(target_c),
            "n_prev": len(prev_basket_c),
            "cost": cost_c,
        },
        "rotation_spot_checks": [
            {"date": d, "sold_match": sm, "bought_match": bm} for (d, sm, bm) in spot_results
        ],
        "cross_validation": {
            "strategy_pnl_compounded_cumret": pnl_cumret,
            "sim_cumret": sim_cumret_2bps,
            "abs_diff": abs(pnl_cumret - sim_cumret_2bps),
            "within_5pp": abs(pnl_cumret - sim_cumret_2bps) < 0.05,
        },
    }
    print("\n===JSON===")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
