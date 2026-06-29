# Portfolio excerpt — strategy-specific values redacted.

"""
compare_ab.py — Generic A/B metric comparison.

Reads two metrics CSVs (variant A vs variant B), aligns them per symbol,
computes per-metric deltas (B - A), and emits a sorted comparison CSV plus a
bar chart of the headline metric delta.

Usage:
    python compare_ab.py <metrics_a.csv> <metrics_b.csv> <out_prefix>

Both inputs must share a 'symbol' key column and the metric columns below.
"""
import sys, pandas as pd, numpy as np
from pathlib import Path
p_a, p_b, out_prefix = sys.argv[1], sys.argv[2], sys.argv[3]
df_a = pd.read_csv(p_a)
df_b = pd.read_csv(p_b)

# Keep only columns we need
keep = [
  "symbol",
  "rl_oos_final","rl_oos_sharpe","rl_oos_cagr","rl_oos_maxdd",
  "rule_oos_final","rule_oos_sharpe","rule_oos_cagr","rule_oos_maxdd",
  "rule_oos_bh_return_pct_100"
]
df_a = df_a[keep].copy(); df_b = df_b[keep].copy()
df_a = df_a.add_suffix("_a"); df_b = df_b.add_suffix("_b")

m = df_a.merge(df_b, left_on="symbol_a", right_on="symbol_b", how="inner")
m = m.rename(columns={"symbol_a":"symbol"}).drop(columns=["symbol_b"])

def d(a,b):
    return (m[b] - m[a])

out = pd.DataFrame({"symbol": m["symbol"]})
# RL deltas (variant B - variant A)
out["d_RL_OOS_Sharpe"] = d("rl_oos_sharpe_a","rl_oos_sharpe_b")
out["d_RL_OOS_CAGR"]   = d("rl_oos_cagr_a","rl_oos_cagr_b")
out["d_RL_OOS_MaxDD"]  = d("rl_oos_maxdd_a","rl_oos_maxdd_b")  # (less negative is better)
out["d_RL_OOS_Final$"] = d("rl_oos_final_a","rl_oos_final_b")

# Rule deltas (sanity)
out["d_Rule_OOS_Sharpe"] = d("rule_oos_sharpe_a","rule_oos_sharpe_b")
out["d_Rule_OOS_CAGR"]   = d("rule_oos_cagr_a","rule_oos_cagr_b")
out["d_Rule_OOS_MaxDD"]  = d("rule_oos_maxdd_a","rule_oos_maxdd_b")
out["d_Rule_OOS_Final$"] = d("rule_oos_final_a","rule_oos_final_b")

# Also include baseline values for quick sorting/context
for k in ["rl_oos_sharpe","rl_oos_cagr","rl_oos_maxdd","rl_oos_final"]:
    out[f"{k}_a"] = m[f"{k}_a"]
    out[f"{k}_b"] = m[f"{k}_b"]

out_csv = Path(f"{out_prefix}_ab_compare.csv")
out.sort_values("d_RL_OOS_Sharpe", ascending=False).to_csv(out_csv, index=False)

# Quick plot: Sharpe deltas bar chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10,5))
s = out.sort_values("d_RL_OOS_Sharpe", ascending=True)
ax.bar(s["symbol"], s["d_RL_OOS_Sharpe"])
ax.set_title("Variant B - Variant A : delta RL OOS Sharpe (higher is better)")
ax.set_ylabel("delta Sharpe")
ax.set_xticklabels(s["symbol"], rotation=45, ha="right")
fig.tight_layout()
png = Path(f"{out_prefix}_ab_sharpe_delta.png")
fig.savefig(png, dpi=150)

print(f"Wrote {out_csv.resolve()}")
print(f"Wrote {png.resolve()}")
