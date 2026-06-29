# Portfolio excerpt — strategy-specific values redacted.

#!/usr/bin/env python3
"""
alt_exec_flatten_eval.py

Evaluate an alternate execution style ("flatten" sells) on top of an
existing policy *without* touching the main pipeline.

- Reads per-day actions (signal + pos_frac) and prices per symbol.
- Simulates a long-only strategy where:
    - SELL -> liquidate entire position (flatten)
    - BUY  -> purchase pos_frac x available cash
- Applies slippage & fees, tracks equity, exports ledgers & plots.

Input options:
  1) Use --make-actions to call your existing pipeline's `export-actions`
     to generate actions CSVs first, using your production models.
  2) Or pre-generate actions yourself and point --actions-dir here.

Outputs:
  ./alt_exec_flatten_runs/<timestamp>/
      |- summary.csv                         # per-symbol metrics
      |- <SYM>/
      |    |- ledger_<SYM>.csv
      |    |- equity_<SYM>.png
      |    |- drawdown_<SYM>.png
      |    |- hist_trades_<SYM>.png
      |- gallery.html                        # quick visual browser

A separate, non-intrusive evaluator.
"""

from __future__ import annotations
import argparse
import csv
import os
import sys
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Helpers for file structure
# ----------------------------

def ts_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

# ----------------------------
# Action CSV loading
# ----------------------------

@dataclass
class ActionRow:
    date: pd.Timestamp
    symbol: str
    signal: int   # BUY=1, SELL=0, HOLD=-1
    pos_frac: float
    ref_price: float


BUY, SELL, HOLD = 1, 0, -1


POSSIBLE_SIGNAL_COLS = [
    "signal", "action", "side", "decision", "a", "sig"
]
POSSIBLE_POSFRAC_COLS = [
    "pos_frac", "position_frac", "pf", "fraction", "size_frac"
]
POSSIBLE_PRICE_COLS = [
    "ref_price", "price", "fill_price", "px", "close", "c"
]
POSSIBLE_DATE_COLS = [
    "date", "day", "dt", "timestamp", "time"
]
POSSIBLE_SYMBOL_COLS = [
    "symbol", "sym", "ticker"
]


def _coerce_signal(series: pd.Series) -> pd.Series:
    """Map various representations to {1,0,-1}."""
    if series.dtype.kind in ("i", "u"):  # ints
        s = series.astype(int)
        # normalize to {-1,0,1}
        s = s.clip(-1, 1)
        return s
    # Strings like BUY/SELL/HOLD or 1/0/-1
    s = series.astype(str).str.upper().str.strip()
    mapping = {
        "BUY": BUY, "LONG": BUY, "1": BUY, "+1": BUY,
        "SELL": SELL, "EXIT": SELL, "0": SELL,
        "HOLD": HOLD, "-1": HOLD, "NONE": HOLD, "WAIT": HOLD
    }
    return s.map(mapping).fillna(HOLD).astype(int)


def _find_col(df: pd.DataFrame, candidates: List[str]) -> str | None:
    cols = {c.lower(): c for c in df.columns}
    for k in candidates:
        if k.lower() in cols:
            return cols[k.lower()]
    return None


def load_actions_csv(path: Path, fallback_symbol: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    # date
    dcol = _find_col(df, POSSIBLE_DATE_COLS)
    if not dcol:
        raise ValueError(f"{path}: could not find a date-like column.")
    df[dcol] = pd.to_datetime(df[dcol])
    # symbol
    scol = _find_col(df, POSSIBLE_SYMBOL_COLS)
    if not scol:
        if fallback_symbol is None:
            raise ValueError(f"{path}: no symbol column and no fallback symbol provided.")
        df[scol := "symbol"] = fallback_symbol
    # signal
    sigcol = _find_col(df, POSSIBLE_SIGNAL_COLS)
    if not sigcol:
        raise ValueError(f"{path}: could not find a signal/action column.")
    df[sigcol] = _coerce_signal(df[sigcol])
    # pos_frac
    pfcol = _find_col(df, POSSIBLE_POSFRAC_COLS)
    if not pfcol:
        # default to 0.3 if absent
        df[pfcol := "pos_frac"] = 0.3
    # price
    pxcol = _find_col(df, POSSIBLE_PRICE_COLS)
    if not pxcol:
        raise ValueError(f"{path}: could not find a price-like column (tried {POSSIBLE_PRICE_COLS}).\n"
                         f"Hint: configure export-actions to include a reference price column, e.g. 'ref_price'.")

    out = (
        df[[dcol, scol, sigcol, pfcol, pxcol]]
        .rename(columns={dcol: "date", scol: "symbol", sigcol: "signal", pfcol: "pos_frac", pxcol: "ref_price"})
        .sort_values(["date"]).reset_index(drop=True)
    )
    return out

# ----------------------------
# Trading simulation (flatten)
# ----------------------------

@dataclass
class TradeLedgerRow:
    date: pd.Timestamp
    symbol: str
    side: str  # BUY/SELL/HOLD
    qty: int
    fill_px: float
    fee_paid: float
    cash: float
    shares: int
    equity: float


def apply_trade_flatten(signal: int, pos_frac: float, price: float, cash: float, shares: int,
                        lot: int = 1, fee_bps: float = 1.0, slip_bps: float = 2.0) -> Tuple[float, int, TradeLedgerRow]:
    """Execute one step of the flatten execution style.

    fee_bps / slip_bps are EXAMPLE defaults for demonstration; tune to your
    venue's actual fee schedule and observed slippage.
    """
    fee = fee_bps / 10_000.0
    slip = slip_bps / 10_000.0

    if signal == BUY:
        eff_px = price * (1.0 + slip)
        budget = max(0.0, cash * float(pos_frac))
        qty = int((budget / eff_px) // lot * lot)
        if qty <= 0:
            eq = cash + shares * price
            row = TradeLedgerRow(date=pd.NaT, symbol="", side="HOLD", qty=0, fill_px=price, fee_paid=0.0,
                                 cash=cash, shares=shares, equity=eq)
            return cash, shares, row
        cost = qty * eff_px
        fees = cost * fee
        new_cash = cash - cost - fees
        new_shares = shares + qty
        eq = new_cash + new_shares * price
        row = TradeLedgerRow(date=pd.NaT, symbol="", side="BUY", qty=qty, fill_px=eff_px, fee_paid=fees,
                             cash=new_cash, shares=new_shares, equity=eq)
        return new_cash, new_shares, row

    if signal == SELL:
        eff_px = price * (1.0 - slip)
        qty = int(shares // lot * lot)  # flatten
        if qty <= 0:
            eq = cash + shares * price
            row = TradeLedgerRow(date=pd.NaT, symbol="", side="HOLD", qty=0, fill_px=price, fee_paid=0.0,
                                 cash=cash, shares=shares, equity=eq)
            return cash, shares, row
        proceeds = qty * eff_px
        fees = proceeds * fee
        new_cash = cash + proceeds - fees
        new_shares = shares - qty
        eq = new_cash + new_shares * price
        row = TradeLedgerRow(date=pd.NaT, symbol="", side="SELL", qty=qty, fill_px=eff_px, fee_paid=fees,
                             cash=new_cash, shares=new_shares, equity=eq)
        return new_cash, new_shares, row

    # HOLD
    eq = cash + shares * price
    row = TradeLedgerRow(date=pd.NaT, symbol="", side="HOLD", qty=0, fill_px=price, fee_paid=0.0,
                         cash=cash, shares=shares, equity=eq)
    return cash, shares, row


def simulate_symbol(df_actions: pd.DataFrame, symbol: str, starting_cash: float, lot: int,
                    fee_bps: float, slip_bps: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ledger_df, perf_df)."""
    cash = float(starting_cash)
    shares = 0
    rows: List[TradeLedgerRow] = []

    for _, r in df_actions.iterrows():
        price = float(r["ref_price"])  # assumed reference/fill basis
        signal = int(r["signal"])      # BUY/SELL/HOLD
        pos_frac = float(r["pos_frac"]) if not pd.isna(r["pos_frac"]) else 0.3

        cash, shares, tr = apply_trade_flatten(signal, pos_frac, price, cash, shares,
                                               lot=lot, fee_bps=fee_bps, slip_bps=slip_bps)
        tr.date = pd.to_datetime(r["date"])  # stamp date
        tr.symbol = symbol
        rows.append(tr)

    led = pd.DataFrame([row.__dict__ for row in rows])
    led["close"] = df_actions["ref_price"].values
    led["equity"] = led["cash"] + led["shares"] * led["close"]
    led["ret"] = led["equity"].pct_change().fillna(0.0)

    # performance summary (daily metrics)
    if len(led) > 1:
        daily_rets = led["ret"].values
        mu, sig = float(np.mean(daily_rets)), float(np.std(daily_rets, ddof=1) or 1e-12)
        sharpe = (mu / sig) * np.sqrt(252.0)
    else:
        mu = sig = sharpe = 0.0

    # drawdown
    roll_max = led["equity"].cummax()
    dd = (led["equity"] / roll_max) - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0

    tot_return = float(led["equity"].iloc[-1] / led["equity"].iloc[0] - 1.0) if len(led) else 0.0

    perf = pd.DataFrame([
        {
            "symbol": symbol,
            "n_days": int(len(led)),
            "trades": int((led["qty"] > 0).sum()),
            "total_return": tot_return,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "final_equity": float(led["equity"].iloc[-1]) if len(led) else starting_cash,
        }
    ])

    return led, perf

# ----------------------------
# Plotting
# ----------------------------

def plot_equity(led: pd.DataFrame, out_png: Path, title: str):
    plt.figure(figsize=(9, 4))
    plt.plot(led["date"], led["equity"], label="Equity")
    plt.title(title)
    plt.xlabel("Date"); plt.ylabel("Equity ($)")
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def plot_drawdown(led: pd.DataFrame, out_png: Path, title: str):
    eq = led["equity"].values
    roll = np.maximum.accumulate(eq)
    dd = (eq / roll) - 1.0
    plt.figure(figsize=(9, 3))
    plt.plot(led["date"], dd)
    plt.title(title + " - Drawdown")
    plt.xlabel("Date"); plt.ylabel("Drawdown")
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def plot_histogram(led: pd.DataFrame, out_png: Path, title: str):
    # per-trade returns where qty>0
    trades = led.loc[led["qty"] > 0].copy()
    if not trades.empty:
        # approximate per-trade change by next-day equity delta around trade timestamps
        # (simple view; true P&L attribution requires more detail)
        rets = trades["equity"].pct_change().dropna().values
    else:
        rets = np.array([])
    plt.figure(figsize=(6, 4))
    if rets.size:
        plt.hist(rets, bins=30)
    plt.title(title + " - Per-trade return (approx)")
    plt.xlabel("Return"); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(out_png); plt.close()

# ----------------------------
# Export-actions orchestration
# ----------------------------

def run_export_actions(symbol: str, actions_dir: Path, start: str, end: str,
                       model_prefix: str, models_dir: Path | None = None,
                       profile: str = "prod") -> Path:
    """Call your existing pipeline to export model actions for one symbol.
    Uses --symbol (singular) and passes an explicit --model path resolved
    from a models folder. Auto-detects './models' or './model'.

    NOTE: the pipeline entry point below is a placeholder; point it at your
    own actions-export script.
    """
    ensure_dir(actions_dir)
    out_csv = actions_dir / f"{symbol}_actions.csv"

    # Resolve model path we want export-actions to load
    if models_dir:
        base_models = Path(models_dir)
    else:
        # auto-detect
        if Path("./models").exists():
            base_models = Path("./models")
        elif Path("./model").exists():
            base_models = Path("./model")
        else:
            base_models = Path("./models")

    model_path = base_models / f"{model_prefix}_{symbol.upper()}.pt"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found for {symbol}: {model_path}. "
            f"Hint: promote your prod weights into '{base_models}' with name '{model_prefix}_{symbol.upper()}.pt'.")

    cmd = [sys.executable, "rl_pipeline.py",
           "export-actions",
           "--symbol", symbol,                 # singular
           "--model", str(model_path),         # explicit model file
           "--start", start,
           "--end", end,
           "--out", str(out_csv),
           "--profile", profile]

    print("[export-actions] ", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"export-actions failed for {symbol}: {e}")

    if not out_csv.exists():
        raise RuntimeError(f"Expected actions CSV not found: {out_csv}")
    return out_csv

# ----------------------------
# Gallery HTML
# ----------------------------

def write_gallery(root: Path, summary: pd.DataFrame):
    cards = []
    for _, r in summary.iterrows():
        sym = r["symbol"]
        sub = root / sym
        eqp = f"{sym}/equity_{sym}.png"
        ddp = f"{sym}/drawdown_{sym}.png"
        cards.append(f"""
<div class='card'>
  <div class='meta'>
    <span class='sym'>{sym}</span>
    <span class='ret'>R: {r['total_return']:.2%}</span>
    <span class='shp'>S: {r['sharpe']:.2f}</span>
    <span class='dd'>DD: {r['max_drawdown']:.1%}</span>
  </div>
  <div class='imgs'>
    <a href='{eqp}'><img src='{eqp}'></a>
    <a href='{ddp}'><img src='{ddp}'></a>
  </div>
</div>
""")
    html = f"""
<!doctype html>
<html><head><meta charset='utf-8'><title>Alt Exec Flatten - Gallery</title>
<style>
body{{font-family:Segoe UI,Roboto,Arial;margin:16px;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px;}}
.card{{border:1px solid #ddd;border-radius:10px;box-shadow:0 1px 3px rgba(0,0,0,.06);padding:8px;background:#fff}}
.card img{{width:100%;height:auto;display:block;margin-bottom:6px}}
.meta{{display:flex;gap:8px;flex-wrap:wrap;font-size:12px;color:#444;align-items:center}}
.sym{{font-weight:700;background:#eef6ff;border-radius:6px;padding:2px 6px}}
.ret,.shp,.dd{{background:#f7f7f7;border-radius:6px;padding:2px 6px}}
</style></head>
<body>
<h1>Alt Exec (flatten) - Summary</h1>
<div class='grid'>
{''.join(cards)}
</div>
</body></html>
"""
    (root / "gallery.html").write_text(html, encoding="utf-8")

# ----------------------------
# Main
# ----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate 'flatten' execution against exported actions.")
    p.add_argument("--symbols", nargs="+", required=True, help="Symbols (space- or comma-separated), e.g. AAA BBB CCC.")
    p.add_argument("--start", required=True, help="Backtest start date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="Backtest end date (YYYY-MM-DD)")
    p.add_argument("--starting-cash", type=float, default=10_000.0, help="Starting cash per symbol ($)")
    p.add_argument("--fee-bps", type=float, default=1.0, help="EXAMPLE default fee in bps per trade (both sides)")
    p.add_argument("--slip-bps", type=float, default=2.0, help="EXAMPLE default slippage in bps per trade")
    p.add_argument("--lot", type=int, default=1, help="Trade lot size (1 = any #shares)")

    # Actions input/output
    p.add_argument("--actions-dir", type=Path, default=Path("./out/actions_flatten"), help="Where to read/write action CSVs")
    p.add_argument("--make-actions", action="store_true", help="Call main pipeline export-actions to produce inputs")

    # If making actions, these are needed:
    p.add_argument("--model-prefix", default="model", help="Model prefix to use when exporting actions")
    p.add_argument("--models-dir", type=Path, default=None, help="Optional: models directory (if your pipeline supports --models-dir)")
    p.add_argument("--profile", default="prod", choices=["prod","exp"], help="Pipeline profile for export-actions")

    # Outputs
    p.add_argument("--out-root", type=Path, default=Path("./alt_exec_flatten_runs"), help="Root output folder")

    return p.parse_args()


def main():
    args = parse_args()

    # Normalize symbols (split on commas if user pasted a list)
    symbols: List[str] = []
    for tok in args.symbols:
        symbols.extend([s.strip().upper() for s in tok.split(',') if s.strip()])
    symbols = sorted(set(symbols))

    run_dir = ensure_dir(args.out_root / ts_stamp())
    print(f"[run] output dir: {run_dir}")

    # Optionally export actions via the main pipeline
    if args.make_actions:
        for sym in symbols:
            run_export_actions(sym, actions_dir=args.actions_dir, start=args.start, end=args.end,
                               model_prefix=args.model_prefix, models_dir=args.models_dir, profile=args.profile)

    # Evaluate per symbol
    summaries = []
    for sym in symbols:
        # Resolve CSV path (allow either SYM.csv or SYM_actions.csv)
        cand1 = args.actions_dir / f"{sym}_actions.csv"
        cand2 = args.actions_dir / f"{sym}.csv"
        if cand1.exists():
            csv_path = cand1
        elif cand2.exists():
            csv_path = cand2
        else:
            raise FileNotFoundError(f"Missing actions CSV for {sym}. Looked for: {cand1} and {cand2}")

        actions = load_actions_csv(csv_path, fallback_symbol=sym)
        # clip to requested window just in case
        actions = actions[(actions["date"] >= pd.to_datetime(args.start)) & (actions["date"] <= pd.to_datetime(args.end))]
        if actions.empty:
            print(f"[warn] No actions in range for {sym}; skipping.")
            continue

        led, perf = simulate_symbol(actions, sym, args.starting_cash, args.lot, args.fee_bps, args.slip_bps)

        # Save per-symbol folder
        sym_dir = ensure_dir(run_dir / sym)
        led.to_csv(sym_dir / f"ledger_{sym}.csv", index=False)

        # Plots
        plot_equity(led, sym_dir / f"equity_{sym}.png", f"{sym} - Equity (flatten)")
        plot_drawdown(led, sym_dir / f"drawdown_{sym}.png", f"{sym}")
        plot_histogram(led, sym_dir / f"hist_trades_{sym}.png", f"{sym}")

        summaries.append(perf)

    if not summaries:
        print("[done] No symbols processed.")
        return

    summary = pd.concat(summaries, ignore_index=True)
    summary.sort_values(["total_return","sharpe"], ascending=[False, False], inplace=True)
    summary.to_csv(run_dir / "summary.csv", index=False)

    write_gallery(run_dir, summary)

    print(f"[done] Wrote results to: {run_dir}")


if __name__ == "__main__":
    main()