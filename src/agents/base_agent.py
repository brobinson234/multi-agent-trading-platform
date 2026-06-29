"""
algo3/agents/base_agent.py — Shared agent infrastructure.

Handles the Claude API agentic loop with tool use, streaming, and prompt
caching.  Subclasses supply a system prompt and call self.run().
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

# Load .env from the repo root (AlgoTrading/) so ANTHROPIC_API_KEY is available
# whether the process was started with or without the variable pre-set.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from algo3.config import MODEL, MAX_TOKENS, THINKING
from algo3.tools.file_reader import TOOL_DEFINITIONS, dispatch


class BaseAgent:
    """
    Wraps the Claude agentic loop (messages → tool_use → tool_result → …).

    Usage:
        class MyAgent(BaseAgent):
            SYSTEM = "You are ..."

            def run(self, prompt: str) -> str:
                return self._run(prompt)
    """

    # Subclasses override this
    SYSTEM: str = "You are a helpful assistant."

    def __init__(self) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Add it to your .env file or export it in the shell."
            )
        self.client = anthropic.Anthropic(api_key=api_key)

    # ── Core agentic loop ──────────────────────────────────────────────────────

    def _run(
        self,
        prompt: str,
        extra_tools: list[dict] | None = None,
        verbose: bool = True,
    ) -> str:
        """
        Run the full tool-use agentic loop and return the final text response.

        Streams each Claude turn to stdout when verbose=True.
        Caches the system prompt across calls (stable prefix).
        """
        # Per-agent tool subset — subclasses set TOOLS to a curated list
        # (e.g., RESEARCHER_TOOLS, ANALYST_TOOLS from file_reader.py). If
        # unset, fall back to the full TOOL_DEFINITIONS for backwards compat.
        agent_tools = getattr(self, "TOOLS", None) or TOOL_DEFINITIONS
        tools = list(agent_tools) + (extra_tools or [])
        messages: list[dict] = [{"role": "user", "content": prompt}]

        while True:
            # Stream the response; collect full content for the loop
            full_content: list[Any] = []
            text_parts: list[str] = []

            with self.client.messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                thinking=THINKING,
                system=[
                    {
                        "type": "text",
                        "text": self.SYSTEM,
                        "cache_control": {"type": "ephemeral"},  # cache stable system prompt
                    }
                ],
                tools=tools,
                messages=messages,
            ) as stream:
                for event in stream:
                    if event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            if verbose:
                                print(event.delta.text, end="", flush=True)
                            text_parts.append(event.delta.text)

                final = stream.get_final_message()
                full_content = final.content

            if verbose and text_parts:
                print()  # newline after streamed text

            # Append assistant turn
            messages.append({"role": "assistant", "content": full_content})

            # Check stop reason
            if final.stop_reason == "end_turn":
                break

            if final.stop_reason != "tool_use":
                # Unexpected stop (max_tokens, refusal, etc.) — return what we have
                break

            # Execute tool calls and feed results back
            tool_results: list[dict] = []
            for block in full_content:
                if block.type != "tool_use":
                    continue
                if verbose:
                    print(f"\n[tool] {block.name}({block.input})")
                result_text = dispatch(block.name, block.input)
                if verbose:
                    preview = result_text[:200].replace("\n", " ")
                    print(f"[tool result] {preview}{'…' if len(result_text) > 200 else ''}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                })

            messages.append({"role": "user", "content": tool_results})

        # Return final text
        return "".join(text_parts) if text_parts else _extract_text(full_content)


def _extract_text(content: list) -> str:
    """Pull plain text out of a content block list."""
    return "".join(
        block.text for block in content
        if hasattr(block, "type") and block.type == "text"
    )