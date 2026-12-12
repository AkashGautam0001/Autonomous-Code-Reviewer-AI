"""
Context window management for multi-turn review sessions.

CONCEPT APPLIED: Context windows — what fits, what gets cut, sliding window strategies.
Also: Message roles — full multi-turn conversation management.
Also: Stop sequences — used during summarisation to delimit output.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional
import anthropic

from core.router import HAIKU

logger = logging.getLogger(__name__)

# Context budget allocation (tokens)
SYSTEM_PROMPT_BUDGET = 3_000      # reserved for system prompt
TOOL_SCHEMA_BUDGET = 2_000        # reserved for tool definitions
RESPONSE_BUDGET = 4_096           # reserved for model output
SAFETY_MARGIN = 1_000             # buffer
HISTORY_SUMMARY_TRIGGER = 0.70    # summarise when history uses >70% of history budget


def estimate_tokens(text: str) -> int:
    """Fast token estimation — code skews high, ~3 chars/token (conservative)."""
    return max(1, len(text) // 3)


def estimate_messages_tokens(messages: list[dict]) -> int:
    """Estimate total tokens in a messages array."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    total += estimate_tokens(str(block.get("text", "") or block.get("content", "")))
    return total


def _as_blocks(content) -> list:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    return list(content)


@dataclass
class ConversationTurn:
    role: str    # "user" | "assistant"
    content: str | list
    token_estimate: int
    turn_index: int
    is_summary: bool = False     # True if this is a compression of prior turns


class ContextManager:
    """
    Manages multi-turn conversation history for long code review sessions.

    Strategy:
      1. Track token usage across all turns
      2. When history > threshold, summarise old turns with Haiku
      3. Inject summary as a special context turn
      4. Always keep the last N turns verbatim for immediate context

    CONCEPT APPLIED: Sliding window + summarisation strategy.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        model_context_limit: int = 200_000,
        min_turns_to_keep: int = 4,
    ):
        self.client = client
        self.model_context_limit = model_context_limit
        self.min_turns_to_keep = min_turns_to_keep

        # Available for conversation history
        self.history_budget = (
            model_context_limit
            - SYSTEM_PROMPT_BUDGET
            - TOOL_SCHEMA_BUDGET
            - RESPONSE_BUDGET
            - SAFETY_MARGIN
        )

        self._turns: list[ConversationTurn] = []
        self._summaries_created = 0
        self._tokens_saved = 0

    def add_turn(self, role: str, content: str | list):
        """Add a new conversation turn."""
        content_str = content if isinstance(content, str) else str(content)
        turn = ConversationTurn(
            role=role,
            content=content,
            token_estimate=estimate_tokens(content_str),
            turn_index=len(self._turns),
        )
        self._turns.append(turn)

        # Auto-compress if we're over budget
        if self._should_compress():
            logger.info("[ContextManager] History budget exceeded — triggering summarisation")
            self._compress_old_turns()

    def get_messages(self) -> list[dict]:
        """
        Return the current message array for an API call.
        Applies sliding window — returns summary + recent turns.
        Follows alternating role rule (user → assistant → user).
        CONCEPT APPLIED: Message roles — alternating user/assistant.
        """
        if not self._turns:
            return []

        result = []
        for turn in self._turns:
            content = turn.content
            if isinstance(content, str) and not content.strip():
                continue
            result.append({"role": turn.role, "content": content})

        # Enforce alternating roles (fix consecutive same-role messages)
        result = self._enforce_alternating_roles(result)
        return result

    def _should_compress(self) -> bool:
        total = sum(t.token_estimate for t in self._turns)
        return total > (self.history_budget * HISTORY_SUMMARY_TRIGGER)

    def _compress_old_turns(self):
        """
        Compress old turns into a summary, keeping recent turns verbatim.
        Uses Haiku (cheap + fast) for summarisation.
        """
        if len(self._turns) <= self.min_turns_to_keep:
            return

        # Keep last N turns, summarise everything before
        keep_from = len(self._turns) - self.min_turns_to_keep
        turns_to_summarise = self._turns[:keep_from]
        turns_to_keep = self._turns[keep_from:]

        # Build text for summarisation
        history_text = "\n".join(
            f"[{t.role.upper()}]: {t.content if isinstance(t.content, str) else str(t.content)[:500]}"
            for t in turns_to_summarise
        )

        old_tokens = sum(t.token_estimate for t in turns_to_summarise)

        try:
            resp = self.client.messages.create(
                model=HAIKU,
                max_tokens=2048,          # includes adaptive thinking tokens
                output_config={"effort": "low"},
                stop_sequences=["<end_summary>"],
                messages=[{
                    "role": "user",
                    "content": (
                        "Summarise this code review conversation segment. "
                        "Preserve: files reviewed, bugs found (with line numbers), "
                        "security issues, key decisions made. Be concise.\n\n"
                        f"<conversation>\n{history_text[:8000]}\n</conversation>\n\n"
                        "Summary (end with <end_summary>):"
                    )
                }]
            )
            # The first block may be a thinking block — join the text blocks only.
            summary_text = "".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text"
            ).strip()
        except Exception as e:
            logger.warning(f"[ContextManager] Summarisation failed: {e} — using truncation fallback")
            summary_text = f"[Prior conversation compressed. {len(turns_to_summarise)} turns summarised.]"

        # Replace old turns with summary
        summary_turn = ConversationTurn(
            role="user",
            content=f"<conversation_summary>\n{summary_text}\n</conversation_summary>",
            token_estimate=estimate_tokens(summary_text),
            turn_index=0,
            is_summary=True,
        )

        new_tokens = summary_turn.token_estimate
        self._tokens_saved += old_tokens - new_tokens
        self._summaries_created += 1

        logger.info(
            f"[ContextManager] Compressed {len(turns_to_summarise)} turns into summary. "
            f"Saved ~{old_tokens - new_tokens:,} tokens."
        )

        self._turns = [summary_turn] + list(turns_to_keep)

    def _enforce_alternating_roles(self, messages: list[dict]) -> list[dict]:
        """
        Ensure messages alternate user/assistant.
        Merges consecutive same-role messages by concatenating content.
        CONCEPT APPLIED: Message roles — alternating role rule.
        """
        if not messages:
            return messages

        fixed = [dict(messages[0])]
        for msg in messages[1:]:
            if msg["role"] == fixed[-1]["role"]:
                # Merge with previous
                prev = fixed[-1]
                if isinstance(prev["content"], str) and isinstance(msg["content"], str):
                    prev["content"] = prev["content"] + "\n\n" + msg["content"]
                else:
                    # Merge as content-block lists so tool_use / tool_result blocks survive
                    prev["content"] = _as_blocks(prev["content"]) + _as_blocks(msg["content"])
            else:
                fixed.append(dict(msg))
        return fixed

    def token_usage_report(self) -> dict:
        total = sum(t.token_estimate for t in self._turns)
        return {
            "current_history_tokens": total,
            "history_budget": self.history_budget,
            "usage_pct": round(total / self.history_budget * 100, 1),
            "turn_count": len(self._turns),
            "summaries_created": self._summaries_created,
            "tokens_saved_by_compression": self._tokens_saved,
        }

    def clear(self):
        """Clear conversation history (start fresh)."""
        self._turns = []
        self._summaries_created = 0
        self._tokens_saved = 0
