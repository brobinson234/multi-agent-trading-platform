"""return_ranker.py — Top-N day ranking utility for Behavior Profile.

Operationalizes the primary success metric from project_goals.md:
profit-weighted-by-move-size — the model's value is in catching big moves
right (long-into-up-day, no-position-into-down-day), not in aggregate
classification accuracy.

Two outputs per symbol:
    top_up_days(returns, N)      → N dates with the largest positive return
    top_down_days(returns, N)    → N dates with the largest negative return

N is chosen by `eval_team_config.adaptive_top_n(history_days)` so that a
symbol with 50 days of inference history isn't being measured against a
top-25 list that requires 250 days to fill.

Look-ahead-bias safety:
    Callers compute "position going into day T" using the PREVIOUS day's
    closing signal, never same-day. This module is signal-agnostic — it
    only ranks realized returns. The look-ahead constraint is enforced
    by the agent that joins returns to position state.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from algo3.eval_team_config import adaptive_top_n


@dataclass(frozen=True)
class RankedDay:
    date: date
    return_pct: float


@dataclass(frozen=True)
class TopRanking:
    top_up:        list[RankedDay]
    top_down:      list[RankedDay]
    n_used:        int          # actual N (post-adaptive)
    history_days:  int          # available history that fed the rule


def rank_top_days(returns: pd.Series, n: int | None = None) -> TopRanking:
    """Rank the largest-magnitude up and down days in a daily-return Series.

    Parameters
    ----------
    returns : pd.Series
        Daily returns indexed by `datetime.date` (or anything coercible to it).
        NaN values are dropped before ranking — don't ask for ranking on a
        partial day.

    n : int, optional
        If provided, use exactly this N. If None, derive via
        `adaptive_top_n(len(returns))`.

    Returns
    -------
    TopRanking
        top_up and top_down each have exactly `n_used` entries (or fewer
        if the series has fewer total observations).
    """
    s = returns.dropna()
    history_days = int(s.size)
    n_used = int(n) if n is not None else adaptive_top_n(history_days)
    n_used = min(n_used, history_days)

    top_up_idx   = s.nlargest(n_used).index
    top_down_idx = s.nsmallest(n_used).index

    def _pack(idx) -> list[RankedDay]:
        out: list[RankedDay] = []
        for d in idx:
            r = float(s.loc[d])
            try:
                if hasattr(d, "date"):
                    d = d.date()
                elif isinstance(d, str):
                    d = date.fromisoformat(d)
            except Exception:
                pass
            out.append(RankedDay(date=d, return_pct=r))
        return out

    return TopRanking(
        top_up=_pack(top_up_idx),
        top_down=_pack(top_down_idx),
        n_used=n_used,
        history_days=history_days,
    )


def capture_rate(top_days: list[RankedDay],
                  positions_by_date: dict,
                  desired_state) -> tuple[int, int, list]:
    """Count how many of `top_days` had position in `desired_state`.

    Returns
    -------
    captured : int
    total    : int
    missed_dates : list[date]
    """
    captured = 0
    total = len(top_days)
    missed: list = []
    if callable(desired_state):
        check = desired_state
    else:
        target = desired_state
        def check(pos):
            return pos == target

    for rd in top_days:
        pos = positions_by_date.get(rd.date)
        if pos is not None and check(pos):
            captured += 1
        else:
            missed.append(rd.date)
    return captured, total, missed