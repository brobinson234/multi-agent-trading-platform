# Safety & oversight patterns

The oversight tier is built around a small set of constraints that make an LLM-driven review
loop **auditable, grounded, and unable to act on its own**. Each pattern below is implemented
in `src/`.

## 1. Hard analysis/execution separation
The oversight tier has no order-submission path. It reads artifacts and writes findings;
acting on a finding requires a human and a separate system. A bug in oversight cannot move
the account. *(AI-control / scalable-oversight pattern.)*

## 2. Descriptive-only during characterization
The synthesis agent (`director.py`) is constrained by its system prompt to **describe, not
prescribe** during the characterization phase: it may not emit "retrain", "rebalance", or
"increase X" recommendations. Intervention rules are added later, on purpose, once baselines
exist. This prevents premature automation of responses to behavior that isn't yet understood.

## 3. Payload-grounded citation
Every numeric claim the synthesis agent makes must reference a specific field in the
deterministic JSON payload it was given. The LLM reasons *over* grounded data; it does not
introduce numbers of its own. This is the main guard against confident fabrication.

## 4. Confidence-weighting
Evaluation-team findings carry an explicit confidence (e.g., small-sample results are
down-weighted). The synthesis step is instructed to discount or footnote low-confidence
findings rather than present them as settled.

## 5. Observation-only flagging
Components that are structurally unstable or still under investigation are flagged as
**observation-only** and are excluded from any live-selection path — and the agents are
instructed not to present them as active. Stable separation between "tracked" and "trusted".

## 6. Least-privilege tooling
Each agent is handed only the read tools it needs (`src/tools/file_reader.py`), scoped to the
symbols and dates in the current review. The Researcher's surface is intentionally minimal
with a capped tool-call budget; the synthesis agent gets no tools at all (pure synthesis).

## 7. Integrity-audit conditioning
The system maintains an audit of its own data pipeline (price-source provenance, cost-model
caveats). Downstream findings are **conditioned on that audit** — suspect inputs are tagged
and their conclusions caveated — rather than the gaps being hidden. Surfacing your own
failure modes is treated as a feature.

## 8. Graceful degradation
Orchestration and alerting (`src/orchestration/orchestrator.py`, `src/ops/cycle_alert.py`)
never raise into the trading path. Failures are captured into state and reported; the
pipeline degrades rather than crashes.

---

## Mapping to alignment concepts

| Pattern here | Concept | Reference |
|---|---|---|
| Hard analysis/execution split; descriptive-only review | Scalable oversight / AI control | Irving et al., 2018 |
| Iterative reward shaping in a deployed agent | Specification gaming / reward hacking | Krakovna et al., 2020 |
| Walk-forward validation across regimes | Goal misgeneralization under shift | Langosco et al., 2022 |
| Explicit regime / drift detection (PSI) | Distribution-shift monitoring | Hubinger et al., 2019 |

These are framings that motivated the design, not claims of new results. The artifact is the
**working, constrained oversight system**.