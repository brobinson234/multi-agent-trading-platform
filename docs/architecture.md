# Architecture

A three-tier system with a hard boundary between **analysis** and **execution**. The
oversight tier (Tier 3) is the focus of this repository.

## Tiers

### Tier 1 — Signal generation
Per-symbol deep-RL policies plus a regime classifier produce directional signals with
position-sizing. Training, reward shaping, and out-of-sample validation live here. The
reward function is the object of study: it is *iteratively re-specified* as the deployed
agent surfaces unintended optima.

### Tier 2 — Execution
A config-driven portfolio constructor turns signals into target weights; an allocator diffs
targets against current positions and submits orders to a brokerage paper account. A
long-running **risk guardian** enforces stop / trailing-stop / take-profit exits on a fixed
cadence. Production changes are staged (snapshot → verify → atomic cutover with rollback).

### Tier 3 — Multi-agent oversight (this repo)
Reads inference logs, ledgers, and evaluation artifacts; characterizes the trading system's
behavior; surfaces findings for human review. **It has no execution path** — by construction
it cannot place a trade. This is the AI-control pattern expressed as a process boundary.

## Daily data flow

```
 Tier 1/2 artifacts                Tier 3 — oversight
 ──────────────────                ───────────────────
 inference logs   ┐
 ledgers          ├──► loaders ──► deterministic        ┐
 evaluation CSVs  ┘     (normalize) Evaluation Team:     │
                                    • behavior profiling │
 external context ──► Researcher ──►• drift (PSI)        ├─► Director ──► Validator ──► human
 (macro/sector/news)                • longevity/decay    │   (synthesis,   (literature   review
                     Analyst ──────►• execution cost     │    descriptive   cross-check,
                     (critiques the                      ┘    only)         flag-only)
                      deterministic brief)
```

Key properties:

- **Deterministic core, LLM at the edges.** The Evaluation Team is plain Python emitting
  JSON. LLM agents (Researcher, Analyst, Director, Validator) reason *over* that grounded
  output; they do not invent the underlying numbers.
- **Typed shared state.** Agents hand off through a typed state container
  (`src/orchestration/state_schema.py`); each writes its own field and logs its reasoning to
  a decision trail.
- **Parallel workers.** Evaluation-team workers run concurrently; the orchestrator collects,
  then synthesizes.
- **Least-privilege tools.** Each agent receives only the file-reader tools it needs
  (`src/tools/file_reader.py`), scoped to the symbols/dates present in the current review.

## Why a separate oversight tier (vs. building it into the trader)

1. **Auditability.** A standalone layer produces a dated, structured record of *what the
   system did and why a change was proposed* — independent of the code that trades.
2. **Control.** No shared execution path means an oversight bug cannot move the account.
3. **Phase discipline.** During the characterization phase the layer is *descriptive only*;
   intervention rules are added later, deliberately, once baselines exist.

## Module reference (in this repo)

| Path | Role |
|---|---|
| `src/agents/base_agent.py` | Shared agent: Anthropic agentic loop, tool dispatch, prompt caching, robust JSON parsing, never-raise network handling |
| `src/agents/researcher.py` | External-context-only agent with a capped tool budget |
| `src/agents/analyst.py` | Critiques the deterministic daily brief; does not recompute |
| `src/agents/director.py` | Constrained synthesis (descriptive-only, citation-required) |
| `src/agents/validator.py` | Flag-only literature cross-check from a trusted-source list |
| `src/agents/evaluation_team/` | Deterministic workers: drift (PSI), longevity/decay, execution-cost, shared utilities |
| `src/orchestration/orchestrator.py` | Pipeline coordinator with per-stage error capture |
| `src/orchestration/state_schema.py` | Typed inter-agent state container |
| `src/allocation/allocator_dynamic.py` | Config-driven position-sizing framework |
| `src/data/` | Atomic daily-bar cache; technical-feature engineering |
| `src/evaluation/` | A/B comparison + adversarial reconstruction/verification harnesses |
| `src/regime/` | Regime-inference interface + prediction/outcome tracker |
| `src/ops/` | Data-quality assertions; never-raise failure alerting |
