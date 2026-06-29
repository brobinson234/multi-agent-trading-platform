"""json_io.py — Defensive JSON I/O for evaluation-team agents.

Two responsibilities:

1. **safe_loads** — strip ``` ```json ``` and ``` ``` ``` markdown fences from
   LLM-produced text before json.loads. LLMs frequently wrap structured output
   in fences even when asked not to; refusing to handle that breaks the
   Director and Validator parsers.

2. **safe_write** — atomic JSON write (write to .tmp, then rename) so a crashed
   process never leaves a half-written report file on disk. Always pretty-prints
   with indent=2 for human readability in algo3/reports/weekly/.

Reading side does NOT auto-coerce types beyond json.loads defaults. Callers
that need typed access should use a schema-checked accessor instead.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_FENCE_OPEN_RX  = re.compile(r"^\s*```(?:json|JSON)?\s*\n?", re.MULTILINE)
_FENCE_CLOSE_RX = re.compile(r"\n?\s*```\s*$", re.MULTILINE)


def strip_fences(text: str) -> str:
    """Remove leading/trailing markdown code fences if present.

    Handles all common LLM variants:
        ```json\n{...}\n```
        ```\n{...}\n```
        {...}            (already clean, no-op)
    """
    if text is None:
        return ""
    s = text.strip()
    if s.startswith("```"):
        s = _FENCE_OPEN_RX.sub("", s, count=1)
    if s.endswith("```"):
        s = _FENCE_CLOSE_RX.sub("", s, count=1)
    return s.strip()


def safe_loads(text: str) -> Any:
    """json.loads after fence-stripping. Raises json.JSONDecodeError on bad input."""
    return json.loads(strip_fences(text))


def safe_write(path: str | Path, obj: Any) -> Path:
    """Atomic JSON write with indent=2. Creates parent dirs.

    Returns the resolved final Path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, p)
    return p


def safe_read(path: str | Path) -> Any:
    """Read JSON from disk. Returns None if file is missing."""
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _json_default(obj):
    # numpy ints/floats, pandas Timestamps, datetime — make sane decisions
    try:
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
    except ImportError:
        pass
    try:
        import datetime as _dt
        if isinstance(obj, (_dt.date, _dt.datetime)):
            return obj.isoformat()
    except ImportError:
        pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")