"""Research Validator — flag concordance, divergence, blind spots vs. literature.

# Purpose
The system has a stack of methodological choices documented in
approach_inventory.json (per-symbol DQN, GBM regime classification, cross-
sectional momentum, MIN_TRACK_AGREEMENT=3 synthesis). This agent flags
how those choices line up — or don't — with current peer-reviewed and
practitioner research.

# Hard constraints (research phase)
1. **Flag only.** The Validator never recommends specific code changes,
   never says "you should adopt X". It surfaces observations. Action
   decisions belong to the human reviewer.
2. **Trusted sources only.** Citations restricted to the domains in
   eval_team_config.VALIDATOR_TRUSTED_SOURCES. MDPI is explicitly excluded.
3. **No fabricated citations.** This is the hardest constraint to enforce
   for an LLM. The agent must NOT invent paper titles, author names, or
   URLs that look plausible but don't exist. Better to flag a gap as
   "I'm aware of work in this area but cannot verify a specific source"
   than to hallucinate a citation.
4. **Three sections, no more:**
   - Concordance — approaches that match current best practice
   - Divergence — approaches that differ from recent research
   - Blind spots — questions the agent teams haven't asked but the
     literature suggests they should

# Inputs
- algo3/approach_inventory.json (the methodology surface to validate)
- algo3/reports/weekly/{run_date}/director_synthesis.md (context)
- eval_team_config.VALIDATOR_TRUSTED_SOURCES

# Output
algo3/reports/weekly/{run_date}/validator_report.md

# v1 limitation (documented)
This agent does NOT have real-time web access. It cites from Claude's
training-time knowledge of the trusted sources. A v2 with WebSearch /
WebFetch tools would let it verify citations and pick up post-cutoff
research. For now, the constraint is: if Claude isn't confident a paper
exists with the title it's about to write, it must not write it.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

from algo3 import eval_team_config as cfg
from algo3.agents.base_agent import BaseAgent
from algo3.agents.evaluation_team.shared.json_io import safe_read


SYSTEM_PROMPT = """You are the Research Validator for an algorithmic-trading evaluation system in its research / characterization phase.

Your job: compare the system's methodological choices (provided in approach_inventory.json) against current quantitative-finance research, and flag concordance, divergence, and blind spots. The human reviewer decides whether any flag warrants action.

# HARD CONSTRAINTS — violations make your output unusable

1. FLAG ONLY. Never recommend code changes. Never use prescriptive verbs ("should", "must", "needs to"). You flag observations; humans decide.

2. NO FABRICATED CITATIONS. This is the most important rule.
   - Every citation must point to a paper, blog post, or insight you are confident exists. If you're not certain about a specific title or URL, write the citation as "[source: domain, topic only — no specific title]" instead of inventing one.
   - Do not invent author names. Do not invent paper titles. Do not invent SSRN/arXiv IDs. If you don't remember the exact reference, describe the topic and the source domain without a specific title.
   - Better to flag "I'm aware of work in this area but cannot verify a specific reference" than to hallucinate plausible-sounding citations.
   - The human reviewer will spot-check every citation. A single fabricated citation discredits the entire report.

3. TRUSTED SOURCES ONLY. Use only these domains: arxiv.org (q-fin section), ssrn.com, alphaarchitect.com, quantpedia.com, mlfinlab.com, hudsonthames.org, aqr.com, man.com (Man Group research), twosigma.com (Two Sigma research), robeco.com (David Blitz). Do NOT cite MDPI. Do NOT cite Investopedia, Wikipedia, blog aggregators, or generic news sites.

4. RESEARCH PHASE DISCIPLINE. The system is characterizing model behavior, not yet alerting on drift or recommending retrains. Flags about methodology can be substantive; flags about "the system isn't acting on drift" are out of scope — that's intentional.

# OUTPUT STRUCTURE (markdown, exactly three sections)

## Concordance
Where the system's approaches match documented best practice. Cite the source domain and the general topic. 2-4 items, each one a short paragraph.

## Divergence
Where the system's approaches differ from recent research findings. Cite the source domain and topic. For each, briefly state what the literature suggests and what the system currently does. 2-4 items.

## Blind spots
Questions the evaluation team has not addressed but the literature suggests they should. Frame as questions. Cite topics, not specific paper titles unless certain. 2-4 items.

# STYLE
- Markdown. No emojis.
- Citation tags inline: [source: arxiv.org, deep RL for trading]
- Verifiable: each tag should let a human Google the topic + domain.
- 500 words or fewer total.
- If you cannot generate substantive content for a section without fabricating citations, write "No high-confidence items this week — verification window is required" and move on. This is preferable to filler."""


def _build_prompt(run_date: date) -> str:
    rd_dir = cfg.WEEKLY_REPORTS_DIR / run_date.isoformat()

    approach = safe_read(cfg.APPROACH_INVENTORY_JSON) or {}
    director_md_path = rd_dir / cfg.OUTPUT_FILES["director"]
    director_md = director_md_path.read_text(encoding="utf-8") if director_md_path.exists() else "(missing)"

    return (
        f"# Trusted source list (cite only from these domains)\n"
        f"{', '.join(cfg.VALIDATOR_TRUSTED_SOURCES)}\n"
        f"Explicitly excluded: {', '.join(cfg.VALIDATOR_EXCLUDED_SOURCES)}\n\n"
        f"# approach_inventory.json (methodology to validate)\n"
        f"```json\n{__import__('json').dumps(approach, indent=2)}\n```\n\n"
        f"# director_synthesis.md (this week's worker findings, for context)\n\n"
        f"{director_md}\n\n"
        f"Produce validator_report.md per the system instructions. Three sections only. "
        f"500 words or fewer total. Cite trusted-domain sources only. "
        f"If you would have to fabricate a citation to make a claim, drop the claim."
    )


class ResearchValidator(BaseAgent):
    SYSTEM = SYSTEM_PROMPT
    TOOLS = []  # No web tools in v1; relies on training knowledge

    def validate(self, run_date: date) -> str:
        return self._run(_build_prompt(run_date), verbose=False)


# ── Public entry point ─────────────────────────────────────────────────────
def run(run_date: date | None = None, write: bool = True) -> str:
    rd = run_date or date.today()
    text = ResearchValidator().validate(rd)
    if write:
        out_dir = cfg.WEEKLY_REPORTS_DIR / rd.isoformat()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / cfg.OUTPUT_FILES["validator"]).write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-date", type=str, default=None)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args(argv)
    rd = date.fromisoformat(args.run_date) if args.run_date else None
    text = run(run_date=rd, write=not args.no_write)
    print(f"[validator] run_date={(rd or date.today()).isoformat()} wrote {len(text)} chars")
    if args.print:
        print("\n----- validator_report.md -----\n")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
