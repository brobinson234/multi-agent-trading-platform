# Portfolio excerpt — strategy-specific values redacted.

#!/usr/bin/env python3
"""
allocator_dynamic.py
--------------------
Compute Market-On-Close orders from:
- Current broker account state (cash, positions)
- A config json that sets per-symbol weights/limits and global risk rules
- Today's signals/snapshot

Usage (typical):
  py allocator_dynamic.py ^
     --config alloc_config.json ^
     --snapshot .\live_snapshot.csv ^
     --signals .\signals_today.csv ^
     --place ^
     --cancel-pending-moc

Notes:
- Requires env vars: ALPACA_API_KEY_ID, ALPACA_API_SECRET_KEY
- Works in cash or margin accounts; honors a cash buffer
- Default is DRY RUN unless --place is passed
- If --signals is omitted, it will try to infer intent from --snapshot (signal/pos_frac columns)

Signals format (CSV):
  symbol,signal,pos_frac
  AAA,BUY,0.40
  BBB,HOLD,0.00
  CCC,SELL,0.00
Where pos_frac is your model's desired fraction intensity (0..1). If absent, BUY=1.0, SELL/HOLD=0.0.

Snapshot format (CSV) must include at least:
  symbol, close[, signal, pos_frac]  (other columns are ignored)
"""

from __future__ import annotations
import argparse, math, sys, csv, os, datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# --------------- Broker SDK (trading) ---------------
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, OrderType
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestTradeRequest, StockLatestQuoteRequest
except Exception as e:
    print("[ERROR] Failed to import alpaca SDK. Install with: pip install alpaca-py", file=sys.stderr)
    raise

# --------------- Utilities ---------------

# Include the fields your snapshot actually has
PRICE_FIELDS = ("price_cutoff", "price_3pm", "close", "price", "mid", "px", "last", "last_price")

def row_price(d: dict) -> float:
    for k in PRICE_FIELDS:
        v = d.get(k)
        try:
            x = float(v)
            if x > 0:
                return x
        except:
            pass
    return 0.0

# ---- Market-data fill for missing prices ----
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest, StockLatestQuoteRequest

def get_data_client() -> StockHistoricalDataClient:
    key = os.getenv("ALPACA_API_KEY_ID") or os.getenv("ALPACA_KEY_ID")
    sec = os.getenv("ALPACA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
    if not key or not sec:
        raise RuntimeError("Missing broker API keys in env.")
    return StockHistoricalDataClient(key, sec)

def ensure_prices(snapshots: Dict[str, dict]):
    """Fill snapshots[sym]['price'] when no usable price is present."""
    def missing_syms():
        return [s for s, row in snapshots.items() if row_price(row) <= 0]

    missing_before = missing_syms()
    if not missing_before:
        return

    dc = get_data_client()

    # Try latest trades
    try:
        resp = dc.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=missing_before))
        data = getattr(resp, "data", resp)
        for sym in missing_before:
            tr = data.get(sym)
            if tr:
                px = float(getattr(tr, "price", 0.0) or getattr(tr, "p", 0.0) or 0.0)
                if px > 0:
                    snapshots[sym]["price"] = px
    except Exception as e:
        print(f"[PRICES] trade fetch error: {e}")

    # Any still missing → latest quote mid
    still = missing_syms()
    if still:
        try:
            qresp = dc.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=still))
            qdata = getattr(qresp, "data", qresp)
            for sym in still:
                qt = qdata.get(sym)
                if qt:
                    ap = float(getattr(qt, "ask_price", 0.0) or getattr(qt, "ap", 0.0) or 0.0)
                    bp = float(getattr(qt, "bid_price", 0.0) or getattr(qt, "bp", 0.0) or 0.0)
                    mid = (ap + bp) / 2.0 if ap > 0 and bp > 0 else (ap or bp)
                    if mid and mid > 0:
                        snapshots[sym]["price"] = mid
        except Exception as e:
            print(f"[PRICES] quote fetch error: {e}")

    # Console breadcrumbs (optional but helpful)
    missing_after = [s for s, row in snapshots.items() if row_price(row) <= 0]
    filled = sorted(set(missing_before) - set(missing_after))
    if filled:
        print(f"[PRICES] filled {len(filled)}: {', '.join(filled[:8])}{'...' if len(filled)>8 else ''}")
    if missing_after:
        print(f"[PRICES] still missing {len(missing_after)}: {', '.join(missing_after[:8])}{'...' if len(missing_after)>8 else ''}")


def read_csv_map(path: str, key_col: str) -> Dict[str, dict]:
    """
    Robust CSV loader:
      - Accepts UTF-8 with/without BOM
      - Normalizes headers: strip BOM/quotes/whitespace, lowercase
      - Normalizes row keys the same way
      - Uses `key_col` (case-insensitive) to build a SYMBOL→row map
    """
    out = {}

    def clean(s: Optional[str]) -> str:
        return (s or "").lstrip("﻿").strip().strip('"').strip("'").lower()

    # utf-8-sig strips BOM automatically if present
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        # Normalize header names
        cleaned_headers = [clean(h) for h in (reader.fieldnames or [])]
        reader.fieldnames = cleaned_headers  # ensures row keys are normalized
        key_col = clean(key_col)

        for row in reader:
            # row keys are already normalized by setting reader.fieldnames
            # but re-clean to be safe in case csv module changes behavior
            norm_row = {clean(k): v for k, v in row.items()}
            key_val = (norm_row.get(key_col) or "").strip().upper()
            if not key_val:
                # skip rows without the key
                continue
            out[key_val] = norm_row

    return out

def parse_bool(s: Optional[str], default=False) -> bool:
    if s is None: return default
    return str(s).strip().lower() in ("1","true","yes","y","on")

@dataclass
class SymCfg:
    weight: float = 0.0           # target portfolio weight (0..1). Can be 0 to disable.
    max_pos_pct: float = 0.25     # per-name hard cap of equity (0..1)
    min_order_usd: float = 25.0   # skip tiny orders
    allow_moc: bool = True        # if false, never place MOC orders for this symbol
    allow_short: bool = False     # long-only default

@dataclass
class GlobalCfg:
    equity_fraction: float = 0.95     # fraction of portfolio_value allowed for risk capital
    min_cash_buffer_pct: float = 0.05 # keep at least this fraction in cash (of portfolio_value)
    max_leverage: float = 1.0         # 1.0 for cash accounts; >1.0 for margin if desired
    default_min_order_usd: float = 25.0

@dataclass
class ExecCfg:
    tif: str = "day"
    submit_after: str = "15:30"   # HH:MM US/Eastern; safeguard to avoid too-early MOC
    cancel_cutoff: str = "15:49"  # last moment we try to cancel existing MOC
    mode: str = "moc"             # "moc" or "market"
    dry_run: bool = True

@dataclass
class Config:
    global_: GlobalCfg
    exec_: ExecCfg
    symbols: Dict[str, SymCfg]

def load_config(path: str) -> Config:
    import json
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    g = raw.get("risk", {})
    e = raw.get("execution", {})
    syms_raw = raw.get("symbols", {})
    # Defaults
    global_ = GlobalCfg(
        equity_fraction = float(g.get("equity_fraction", 0.95)),
        min_cash_buffer_pct = float(g.get("min_cash_buffer_pct", 0.05)),
        max_leverage = float(g.get("max_leverage", 1.0)),
        default_min_order_usd = float(g.get("default_min_order_usd", 25.0)),
    )
    exec_ = ExecCfg(
        tif = str(e.get("time_in_force", "day")).lower(),
        submit_after = str(e.get("submit_after", "15:30")),
        cancel_cutoff = str(e.get("cancel_cutoff", "15:49")),
        mode = str(e.get("order_type", "moc")).lower(),
        dry_run = not bool(e.get("place_by_default", False)),
    )
    symbols: Dict[str, SymCfg] = {}
    for sym, cfg in syms_raw.items():
        symbols[sym.upper()] = SymCfg(
            weight = float(cfg.get("weight", 0.0)),
            max_pos_pct = float(cfg.get("max_pos_pct", 0.25)),
            min_order_usd = float(cfg.get("min_order_usd", global_.default_min_order_usd)),
            allow_moc = parse_bool(cfg.get("moc", True), True),
            allow_short = parse_bool(cfg.get("allow_short", False), False),
        )
    return Config(global_=global_, exec_=exec_, symbols=symbols)

# --------------- Broker helpers ---------------
def get_trading_client() -> TradingClient:
    key = os.getenv("ALPACA_API_KEY_ID")
    secret = os.getenv("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Missing ALPACA_API_KEY_ID or ALPACA_API_SECRET_KEY in environment.")
    return TradingClient(key, secret, paper=True)

def read_account_and_positions(tc: TradingClient):
    acct = tc.get_account()
    # Positions map: sym -> (qty, market_value_usd, avg_entry)
    pos_map: Dict[str, Tuple[float,float,float]] = {}
    for p in tc.get_all_positions():
        sym = p.symbol.upper()
        qty = float(p.qty)
        mv = float(p.market_value)
        avg = float(p.avg_entry_price) if p.avg_entry_price else 0.0
        pos_map[sym] = (qty, mv, avg)
    info = {
        "portfolio_value": float(acct.portfolio_value),
        "cash": float(acct.cash),
        "buying_power": float(acct.buying_power),
        "multiplier": float(acct.multiplier) if hasattr(acct, "multiplier") and acct.multiplier else 1.0,
        "pattern_day_trader": acct.pattern_day_trader,
        "account_blocked": acct.account_blocked,
        "shorting_enabled": acct.shorting_enabled
    }
    return info, pos_map

# --------------- Core allocation ---------------
def build_targets(
    cfg: Config,
    snapshots: Dict[str, dict],
    signals: Optional[Dict[str, dict]],
    acct_info: dict,
    positions: Dict[str, Tuple[float,float,float]]
):
    pv = acct_info["portfolio_value"]
    cash = acct_info["cash"]
    max_equity_to_use = pv * cfg.global_.equity_fraction
    min_cash_buffer = pv * cfg.global_.min_cash_buffer_pct

    # First pass: compute raw dollar targets by weight and (optional) pos_frac
    raw_targets: Dict[str, float] = {}
    for sym, scfg in cfg.symbols.items():
        if sym not in snapshots:  # skip symbols not in today's data
            continue
        price = row_price(snapshots[sym])
        if price <= 0:
            continue
        w = max(0.0, scfg.weight)
        desired = w * max_equity_to_use  # base target
        # If we have a per-symbol pos_frac (from signals), scale target up/down
        if signals and sym in signals:
            row = signals[sym]
            sig = (row.get("signal") or "").strip().upper()
            pos_frac = row.get("pos_frac")
            try:
                pos_frac = float(pos_frac) if pos_frac not in (None,"") else None
            except:
                pos_frac = None
            if sig == "SELL":
                desired = 0.0
            elif sig == "HOLD":
                # keep as weight-based desired target (optional: scale by pos_frac if provided)
                if pos_frac is not None:
                    desired *= max(0.0, min(1.0, pos_frac))
            elif sig == "BUY":
                if pos_frac is not None:
                    desired *= max(0.0, min(1.0, pos_frac))
            # Unknown signal: leave as weight target
        raw_targets[sym] = desired

    # Enforce per-name caps
    targets: Dict[str, float] = {}
    for sym, target in raw_targets.items():
        cap = cfg.symbols[sym].max_pos_pct * pv
        targets[sym] = min(target, cap)

    # Compute current values and deltas
    deltas: Dict[str, float] = {}
    current_sum = 0.0
    for sym, target in targets.items():
        cur_mv = positions.get(sym, (0.0, 0.0, 0.0))[1]
        current_sum += cur_mv
        deltas[sym] = target - cur_mv

    # Respect cash buffer: total net buys cannot exceed (cash - buffer)
    net_buy_needed = sum(max(0.0, d) for d in deltas.values())
    budget = max(0.0, cash - min_cash_buffer)
    scale = 1.0 if net_buy_needed == 0 else min(1.0, budget / net_buy_needed)

    if scale < 1.0:
        # Scale down buys proportionally
        for sym, d in deltas.items():
            if d > 0:
                deltas[sym] = d * scale

    # Round to whole shares based on latest price, drop micro-orders
    plan: Dict[str, int] = {}
    for sym, d in deltas.items():
        price = row_price(snapshots[sym])
        if price <= 0: continue
        usd = abs(d)
        min_order = cfg.symbols[sym].min_order_usd
        if usd < min_order:
            continue
        qty = math.floor(usd / price) if d > 0 else -math.floor(usd / price)
        if qty != 0:
            plan[sym] = qty

    return plan, targets, deltas

# --------------- Order placement ---------------
def place_or_preview(
    tc: TradingClient,
    cfg: Config,
    plan: Dict[str, int]
):
    results = []
    tif_map = {
        "day": TimeInForce.DAY,
        "gtc": TimeInForce.GTC,
        "opg": TimeInForce.OPG,
        "cls": TimeInForce.CLS,
        "ioc": TimeInForce.IOC,
        "fok": TimeInForce.FOK,
    }
    tif_enum = tif_map.get(cfg.exec_.tif, TimeInForce.DAY)

    for sym, qty in plan.items():
        scfg = cfg.symbols.get(sym, SymCfg())
        if not scfg.allow_moc and cfg.exec_.mode == "moc":
            results.append((sym, qty, "SKIP (moc disabled)"))
            continue
        side = OrderSide.BUY if qty > 0 else OrderSide.SELL
        q = abs(qty)

        if cfg.exec_.dry_run:
            results.append((sym, qty, "DRY-RUN"))
            continue

        if cfg.exec_.mode == "moc":
            # MOC = market order with time_in_force=cls
            req = MarketOrderRequest(
                symbol=sym,
                qty=q,
                side=side,
                time_in_force=TimeInForce.CLS,
            )
        else:
            req = MarketOrderRequest(
                symbol=sym,
                qty=q,
                side=side,
                time_in_force=tif_enum,
            )
        try:
            order = tc.submit_order(req)
            results.append((sym, qty, f"SUBMITTED {order.id}"))
        except Exception as e:
            results.append((sym, qty, f"ERROR {e}"))
    return results

def cancel_existing_moc(tc: TradingClient):
    req = GetOrdersRequest(status="open")
    orders = tc.get_orders(filter=req)
    cancelled = 0
    for o in orders:
        # No direct "is MOC" flag; heuristic: cls TIF and market type
        tif = getattr(o, "time_in_force", "day")
        typ = getattr(o, "type", "market")
        if str(tif).lower() == "cls" and str(typ).lower() == "market":
            try:
                tc.cancel_order_by_id(o.id)
                cancelled += 1
            except Exception:
                pass
    return cancelled

# --------------- Main ---------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="alloc_config.json")
    ap.add_argument("--snapshot", required=True, help="live_snapshot.csv (needs symbol,close columns)")
    ap.add_argument("--signals", help="signals_today.csv (symbol,signal,pos_frac)")
    ap.add_argument("--place", action="store_true", help="submit orders (default is dry-run)")
    ap.add_argument("--cancel-pending-moc", action="store_true", help="cancel existing MOC orders first")
    ap.add_argument("--debug", action="store_true", help="print per-symbol target/current/delta and reason")

    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.place:
        cfg.exec_.dry_run = False

    snapshots = read_csv_map(args.snapshot, "symbol")
    signals   = read_csv_map(args.signals, "symbol") if args.signals else None
    ensure_prices(snapshots)

    tc = get_trading_client()
    acct_info, positions = read_account_and_positions(tc)

    print(f"[ACCOUNT] PV=${acct_info['portfolio_value']:.2f} | Cash=${acct_info['cash']:.2f} | BP=${acct_info['buying_power']:.2f}")
    print(f"[POSITIONS] {len(positions)} open symbols")

    if args.cancel_pending_moc:
        n = cancel_existing_moc(tc)
        print(f"[CANCEL] Cancelled {n} pending MOC orders")

    plan, targets, deltas = build_targets(cfg, snapshots, signals, acct_info, positions)

    if args.debug:
        print("\n[DEBUG] per-symbol targeting")
        print("symbol | price | cur_mv | target | delta | min_usd | est_shares | action")
        for sym in cfg.symbols.keys():
            in_snap = sym in snapshots
            price   = row_price(snapshots.get(sym, {})) if in_snap else 0.0
            target  = targets.get(sym, 0.0)
            cur_mv  = positions.get(sym, (0.0,0.0,0.0))[1]
            delta   = target - cur_mv
            min_usd = cfg.symbols[sym].min_order_usd
            est_sh  = 0 if price <= 0 else int(abs(delta)//price)

            if sym in plan:
                action = f"PLAN {plan[sym]:+d}"
            else:
                action = ("no_snapshot" if not in_snap else
                        "no_price" if price <= 0 else
                        "below_min_usd" if abs(delta) < min_usd else
                        "rounds_to_zero" if est_sh == 0 else
                        "capped_or_zero_for_signal")

            print(f"{sym:6} | {price:7.2f} | {cur_mv:8.2f} | {target:8.2f} | {delta:8.2f} | {min_usd:7.2f} | {est_sh:10d} | {action}")

        print()

    # Pretty print plan
    rows = []
    for sym, qty in sorted(plan.items()):
        price = row_price(snapshots[sym])
        usd = qty * price
        rows.append((sym, qty, f"${usd:,.2f}"))
    if not rows:
        print("[PLAN] No orders to place (all deltas below min_order_usd or already at target).")
    else:
        print("[PLAN] Orders:")
        for r in rows:
            print(f"  {r[0]:<6} {r[1]:>6} ≈ {r[2]}")

    results = place_or_preview(tc, cfg, plan)
    for sym, qty, status in results:
        print(f"[{sym}] {qty:+d} -> {status}")

if __name__ == "__main__":
    main()