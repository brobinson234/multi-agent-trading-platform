# multi-agent-trading-platform

**A live, multi-agent trading-and-oversight system used as an empirical testbed for AI oversight and reward specification.**

This repository is a curated, sanitized excerpt of a production system that runs daily on a
brokerage *paper* account. It is published to demonstrate the **architecture and safety
engineering** — not the trading strategy. Strategy parameters, model weights, symbol
universes, and live performance numbers are intentionally **not** included (see
[What's here vs. what's private](#whats-here-vs-whats-private)).

The system pairs a deployed reinforcement-learning trading engine with a **multi-agent
oversight layer** (built on the Anthropic / Claude agentic loop) that observes, critiques,
and characterizes the trading system's behavior — but is architecturally forbidden from
executing trades. That separation, and the constraints placed on the agents, are the point.

---

## Why this exists: oversight and reward specification as an empirical problem

Most published work on reward hacking and oversight is studied in toy environments or in
the abstract. This system grew out of a concrete, recurring problem in a *deployed* RL agent:

> You specify a reward function you believe captures what you want. You deploy it. The agent
> finds an unintended optimum (e.g., over-trading to harvest short-horizon noise, or
> concentrating into a few volatile names). You add a constraint. It finds the next one.
> You iterate.

That loop — **iterative reward specification under distribution shift** — is the research
motivation. The trading domain is a forcing function: it produces real, adversarial,
non-stationary behavior, and it makes the cost of a mis-specified objective legible.

The second motivation is **oversight**: rather than letting the learning system silently
change its own behavior, a separate layer of agents *characterizes* what the system is doing
before any human changes the reward, the model, or the allocation rules. "Understand the
failure modes before you automate the response" is enforced structurally, not by convention.

### Mapping to named problems in the literature

| System component | Alignment / safety concept | Representative reference |
|---|---|---|
| Iterative reward shaping (turnover, drawdown, volatility, regime penalties) | Specification gaming / reward hacking | Krakovna et al., 2020 |
| Walk-forward (not backtest) validation across regimes | Goal misgeneralization under distribution shift | Langosco et al., 2022 |
| Explicit regime / distribution-shift detection | Distributional-shift monitoring | Hubinger et al., 2019 |
| Oversight layer that reviews the trading system but cannot act | Scalable oversight / AI control | Irving et al., 2018 |

These mappings are framing, not claims of novel results. The contribution this repo
demonstrates is **engineering**: a working, constrained, auditable oversight architecture.

---

## Architecture

Three tiers with a hard separation between **analysis** and **execution**:

```
            ┌─────────────────────────────────────────────────────────────┐
            │  TIER 1 — Signal generation                                   │
            │  Deep-RL per-symbol policies + regime classification          │
            │  (training, reward shaping, OOS validation)                   │
            └───────────────────────────┬───────────────────────────────────┘
                                        │ signals
            ┌───────────────────────────▼───────────────────────────────────┐
            │  TIER 2 — Execution                                            │
            │  Config-driven portfolio construction + allocation            │
            │  Risk guardian (stop / trail / take-profit), staged rollout   │
            └───────────────────────────┬───────────────────────────────────┘
                                        │ live state, ledgers, inference logs
            ┌───────────────────────────▼───────────────────────────────────┐
            │  TIER 3 — Multi-agent oversight  (this repo's focus)          │
            │  Reads everything. Characterizes behavior. Proposes nothing   │
            │  that executes. ► NEVER places a trade. ◄                      │
            └───────────────────────────────────────────────────────────────┘
```

The oversight tier has **no execution path**. It can read inference logs, ledgers, and
evaluation artifacts; it produces structured findings and human-readable syntheses; every
change it might motivate goes through a human. This is the AI-control pattern expressed as a
process boundary.

See [`docs/architecture.md`](docs/architecture.md) for the full diagram and data flow.

---

## The multi-agent oversight loop

Built directly on the Anthropic API agentic loop (tool use, prompt caching, structured
JSON outputs). Each agent has a narrow mandate and a least-privilege tool surface.

```
Researcher ──► Analyst ──► Evaluation Team (parallel workers) ──► Director ──► Validator
 external      critiques    deterministic characterization        synthesis   literature
 context       the brief    (drift, longevity, execution cost,    (no recs)   cross-check
 only          (no recompute) behavior profiling)                             (flag-only)
```

- **Researcher** — gathers *external* context only (macro, sector, news framing). Tool
  surface deliberately minimal; capped tool-call budget per run.
- **Analyst** — critiques the deterministic daily brief: what it missed, conflicts it
  glossed over, signal-quality caveats. Explicitly does **not** recompute allocations.
- **Evaluation Team** — deterministic (no-LLM) workers that each emit grounded JSON:
  behavior profiling, feature **drift** (PSI), model **longevity**/decay curves, and
  **execution-cost** characterization. Workers run in parallel.
- **Director** — an LLM synthesis step under hard constraints: *descriptive only* (no
  "retrain"/"rebalance" recommendations during the characterization phase), every numeric
  claim must cite a specific field in the payload, and low-confidence findings are
  down-weighted.
- **Validator** — flags concordance/divergence vs. published literature in *flag-only* mode,
  restricted to a fixed list of trusted sources, and forbidden from fabricating citations.

The safety-relevant patterns — descriptive-only constraints, payload-grounded citation,
confidence-weighting, observation-only flagging, least-privilege tooling, and conditioning
findings on a data-integrity audit — are documented in
[`docs/safety-and-oversight.md`](docs/safety-and-oversight.md).

---

## Engineering discipline

- **Walk-forward, not backtest.** Models are validated on rolling out-of-sample windows with
  overlapping evaluation, to surface goal misgeneralization rather than hide it.
- **Outcome metric weighted by move size.** Success is measured by capture of large favorable
  moves and avoidance of large adverse ones — not raw direction accuracy — because not all
  errors cost the same. (Methodology only here; live numbers are private.)
- **Staged deployment.** Every production change goes through snapshot → shadow/verify →
  atomic cutover with a written rollback path and a pre-stated "what normal looks like" doc.
- **Self-aware data integrity.** The system maintains an integrity audit of its own data
  pipeline and *conditions downstream findings on it* (price-source provenance, cost-model
  caveats) rather than hiding gaps.
- **Graceful degradation.** Orchestration and alerting never raise into the trading path;
  failures are captured and reported, not propagated.

See [`docs/design-decisions.md`](docs/design-decisions.md).

---

## Tech stack

Python · PyTorch (deep-RL policies) · Anthropic API / Claude (oversight agents) ·
a brokerage REST API for paper execution. Developed with Claude Code.

---

## Repository map

```
multi-agent-trading-platform/
├── README.md                     ← you are here
├── docs/
│   ├── architecture.md           ← full architecture + data flow
│   ├── safety-and-oversight.md   ← oversight constraints + alignment mapping
│   └── design-decisions.md       ← validation, metrics, deployment rigor
├── src/
│   ├── agents/                   ← the oversight loop (Claude agentic loop)
│   │   ├── base_agent.py         ← shared agent: tool use, caching, JSON parsing
│   │   ├── researcher.py  analyst.py  director.py  validator.py
│   │   └── evaluation_team/      ← deterministic characterization workers
│   ├── orchestration/            ← pipeline coordinator + typed shared state
│   ├── allocation/               ← config-driven position-sizing framework
│   ├── data/                     ← atomic caching + feature engineering
│   ├── evaluation/               ← A/B + adversarial verification harnesses
│   ├── regime/                   ← regime-inference interface + outcome tracker
│   ├── ops/                      ← data-quality checks + never-raise alerting
│   └── tools/                    ← least-privilege file-reader tool definitions
├── examples/                     ← sample config (placeholder values)
└── requirements.txt
```

> **Note:** `src/` is a curated *architecture excerpt*. Files are sanitized and some import
> private modules that are not included, so the tree is meant to be read, not run end-to-end.

---

## What's here vs. what's private

**Here (public):** the multi-agent oversight architecture, agent constraints and safety
patterns, the config-driven allocation framework, caching and feature-engineering
infrastructure, evaluation/verification harnesses, and the design-decision narrative.

**Not here (private):** trading-strategy logic and parameters (reward shaping,
hyperparameters, thresholds, selection rules), symbol universes, trained model weights, live
ledgers, real performance numbers, and all credentials. Values that would let someone *run
the strategy* have been removed or replaced with placeholders.

---

## License

[MIT](LICENSE) — covers the code presented here as an engineering portfolio. It is not
trading advice and is not a runnable trading system.