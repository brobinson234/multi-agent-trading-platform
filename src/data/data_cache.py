# Portfolio excerpt — strategy-specific values redacted.

"""
data_cache.py — Shared daily-bar cache for model inference paths.

The regime/momentum models aggregate 30-second bars to daily OHLCV on every
inference. Same input → same output, redundantly recomputed every cycle. This
module caches the daily DataFrame per symbol, keyed on the source 30s file's
mtime+size.

Cache layout:
    cache/daily_bars/{SYMBOL}.parquet     # daily OHLCV (cached output)
    cache/daily_bars/{SYMBOL}.meta.json   # {mtime, size, rows} of source 30s

On every call:
    1. Read source 30s file mtime+size.
    2. If cache file exists AND meta matches → load parquet, slice by as_of_date, return.
    3. Else → call original load_30s_to_daily, write parquet + meta, return.

History invariant: this only caches the deterministic 30s→daily aggregation step.
Inference outputs are still written per-cycle; downstream quality/PnL files still
rebuild. The cache only avoids re-aggregating data we've already aggregated.

Concurrency: writes are atomic (write to .tmp, then rename). Multiple parallel
processes can read concurrently; concurrent writers will both produce the same
output and the last rename wins. Either way the cache stays consistent.
"""
from __future__ import annotations

import json
import os
import datetime as _dt
from pathlib import Path
from typing import Callable

import pandas as pd

# Cache root: <package>/cache/daily_bars/
_THIS_DIR = Path(__file__).resolve().parent
CACHE_DIR = _THIS_DIR / "cache" / "daily_bars"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _source_meta(csv_path: Path) -> dict | None:
    """Return metadata fingerprint of source 30s file, or None if missing."""
    if not csv_path.exists():
        # Try parquet alternative
        pq = csv_path.with_suffix(".parquet")
        if not pq.exists():
            return None
        st = pq.stat()
        return {"path": str(pq), "mtime": st.st_mtime_ns, "size": st.st_size}
    st = csv_path.stat()
    return {"path": str(csv_path), "mtime": st.st_mtime_ns, "size": st.st_size}


def _cache_paths(symbol: str) -> tuple[Path, Path]:
    sym = symbol.upper()
    return CACHE_DIR / f"{sym}.parquet", CACHE_DIR / f"{sym}.meta.json"


def _cache_is_fresh(meta_path: Path, src_meta: dict) -> bool:
    if not meta_path.exists():
        return False
    try:
        cached_meta = json.loads(meta_path.read_text())
    except Exception:
        return False
    return (
        cached_meta.get("mtime") == src_meta["mtime"]
        and cached_meta.get("size") == src_meta["size"]
        and cached_meta.get("path") == src_meta["path"]
    )


def _atomic_write_parquet(df: pd.DataFrame, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_write_meta(meta: dict, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, dst)


def _slice_as_of(daily: pd.DataFrame, as_of_date) -> pd.DataFrame | None:
    """Apply as_of_date slice to a cached daily DataFrame."""
    if as_of_date is None or daily is None or daily.empty:
        return daily
    if isinstance(as_of_date, str):
        as_of_date = _dt.date.fromisoformat(as_of_date)
    out = daily[daily["date"] <= as_of_date]
    return None if out.empty else out.reset_index(drop=True)


def cached_load(
    symbol: str,
    data_dir: str | Path,
    fallback_loader: Callable[..., pd.DataFrame | None],
    as_of_date=None,
) -> pd.DataFrame | None:
    """Cached wrapper around a 30s→daily loader.

    Always caches the FULL daily aggregation (as_of_date=None). Slicing by
    as_of_date happens after cache load — keeps the cache key independent
    of the historical-backfill parameter.

    fallback_loader: the original load_30s_to_daily function. Will be called
        with (symbol, data_dir) only when the cache misses. Must return the
        full unfiltered daily DataFrame, or None.
    """
    sym = symbol.upper()
    csv_path = Path(data_dir) / f"{sym}_30s.csv"
    src_meta = _source_meta(csv_path)
    if src_meta is None:
        # Source file doesn't exist in either CSV or parquet form
        return fallback_loader(symbol, data_dir)

    cache_pq, cache_meta = _cache_paths(sym)

    if cache_is_fresh := _cache_is_fresh(cache_meta, src_meta):
        try:
            daily = pd.read_parquet(cache_pq)
            if "date" in daily.columns:
                # Parquet roundtrip can convert date dtype — coerce back
                daily["date"] = pd.to_datetime(daily["date"]).dt.date
            return _slice_as_of(daily, as_of_date)
        except Exception:
            # Cache file corrupted; fall through to recompute
            pass

    # Cache miss or stale or corrupt — recompute the FULL aggregation
    daily = fallback_loader(symbol, data_dir)
    if daily is None or daily.empty:
        return daily

    # Persist for next time (date column needs to be writable to parquet)
    try:
        to_write = daily.copy()
        if "date" in to_write.columns:
            to_write["date"] = pd.to_datetime(to_write["date"])
        _atomic_write_parquet(to_write, cache_pq)
        _atomic_write_meta(src_meta, cache_meta)
    except Exception as e:
        print(f"[data_cache] WARN: failed to write cache for {sym}: {e}")

    return _slice_as_of(daily, as_of_date)


def cache_stats() -> dict:
    """Return basic stats about the cache (debug helper)."""
    files = list(CACHE_DIR.glob("*.parquet"))
    metas = list(CACHE_DIR.glob("*.meta.json"))
    total_bytes = sum(p.stat().st_size for p in files)
    return {
        "cache_dir":     str(CACHE_DIR),
        "n_parquet":     len(files),
        "n_meta":        len(metas),
        "total_size_kb": total_bytes // 1024,
    }


def invalidate_all() -> int:
    """Wipe every cache entry. Returns count of files removed. Mostly for tests."""
    n = 0
    for p in list(CACHE_DIR.glob("*")):
        try:
            p.unlink()
            n += 1
        except Exception:
            pass
    return n