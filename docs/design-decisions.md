# Design decisions

The decisions below shaped the system more than any single model did. Each is stated with the
problem it addresses.

## Walk-forward validation, not backtesting
**Problem:** in-sample backtests reward overfitting and hide regime-dependence.
**Decision:** validate on rolling out-of-sample windows with overlapping evaluation, and
report results with `(window, cost, harness)` metadata rather than selecting a "best" window.
This makes goal misgeneralization visible instead of hiding it behind a flattering curve.

## Outcome weighted by move size, not direction accuracy
**Problem:** direction-matching accuracy treats a 0.1% miss and a 9% miss identically, which
is the wrong objective for a P&L-driven system.
**Decision:** measure success by **capture of large favorable moves** and **avoidance of
large adverse moves**. A sub-50% hit rate can still be strongly positive-expectancy if the
wins are larger and concentrated in the minority of big-move days. (Methodology only — live
figures are private.) This choice embeds "not all errors cost the same" into evaluation.

## Separate analysis from execution
**Problem:** a monitoring/optimization layer that can also trade is one bug away from moving
real money for the wrong reason.
**Decision:** the oversight tier has no execution path; proposals route through a human. See
[`safety-and-oversight.md`](safety-and-oversight.md).

## Deterministic core, LLM at the edges
**Problem:** LLMs are excellent at synthesis and terrible as a source of ground-truth numbers.
**Decision:** compute all metrics deterministically; let LLM agents reason over that grounded
JSON with a citation requirement. This bounds where fabrication can enter.

## Phase discipline: characterize before you automate
**Problem:** setting drift/decay thresholds before you have baselines bakes in guesses.
**Decision:** run a descriptive-only characterization phase first; add intervention rules
later, deliberately. The agents are constrained to descriptive output during this phase.

## Staged deployment with rollback
**Problem:** silent failures in a daily automated system are expensive and hard to detect.
**Decision:** every production change goes snapshot → shadow/verify → atomic cutover, each
with a written rollback path and a pre-stated "what normal looks like" document. Adversarial
verification harnesses (`src/evaluation/verify_*.py`) independently reconstruct outputs to
catch silent drift.

## Config-driven strategy, framework-only code
**Problem:** strategy parameters baked into code can't be tuned safely and leak IP.
**Decision:** the allocation framework (`src/allocation/allocator_dynamic.py`) is pure
infrastructure — all weights, limits, and execution rules come from external config. The
public code is the *framework*; the parameters stay private.

## Self-aware data integrity
**Problem:** trusting your own pipeline blindly is how corrupted inputs become confident
conclusions.
**Decision:** maintain an integrity audit and condition downstream findings on it
(provenance flags, cost-model caveats), rather than hiding the gaps.
