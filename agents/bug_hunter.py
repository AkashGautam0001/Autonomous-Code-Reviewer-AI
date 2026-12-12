"""
agents/bug_hunter.py
━━━━━━━━━━━━━━━━━━━
The core review agent (used for every agent type: bug hunter, security auditor,
refactor advisor, test writer, architect). Runs the tool-use loop:

  1. Receives the sanitised, line-numbered code chunk inline
  2. Optionally reads related files / searches / analyses imports for context
  3. Produces structured XML findings that ReviewParser turns into Finding objects

CONCEPTS APPLIED:
- Tool-use loop (LLM decides → calls tool → receives result → continues)
- Parallel tool calls (all tool_use blocks of one turn run concurrently and
  their results go back in a single user message)
- Adaptive thinking + per-task effort (via ModelRouter)
- Role prompting, XML output structure
"""

import logging
import concurrent.futures
from typing import Optional
import anthropic

from core.router import ModelRouter, TaskType
from core.parser import ReviewParser
from tools.definitions import TOOL_SCHEMAS, ToolExecutor, TOOL_ERROR_PREFIX
from prompts.all_prompts import build_agent_system_prompt

logger = logging.getLogger(__name__)

MAX_TOOL_LOOP_ITERATIONS = 12   # prevent runaway loops; the last turn forces an answer
MAX_PARALLEL_TOOLS = 4

AGENT_TASKS = {
    "bug_hunter": TaskType.BUG_DETECTION,
    "security_auditor": TaskType.SECURITY_AUDIT,
    "refactor_advisor": TaskType.REFACTOR_ADVICE,
    "test_writer": TaskType.TEST_GENERATION,
    "architect": TaskType.ARCHITECTURE_ANALYSIS,
}

FINAL_ANSWER_NUDGE = (
    "You have used your tool budget. Do not call any more tools — "
    "produce your final answer now in the required XML format."
)


class AgentError(RuntimeError):
    """The agent could not produce a usable answer (refusal, truncation, ...)."""


def text_of(content) -> str:
    """Concatenate the text blocks of a response (skips thinking / tool_use blocks)."""
    return "".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")


class BugHunterAgent:
    """
    Autonomous review agent. Runs a multi-turn tool-use loop until the model
    has produced its structured findings.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        router: ModelRouter,
        executor: ToolExecutor,
        agent_type: str = "bug_hunter",
        n_shots: int = 2,
    ):
        if agent_type not in AGENT_TASKS:
            raise ValueError(f"Unknown agent type '{agent_type}'. Valid: {', '.join(AGENT_TASKS)}")
        self.client = client
        self.router = router
        self.executor = executor
        self.agent_type = agent_type
        self.n_shots = n_shots
        self.parser = ReviewParser()

    def review(
        self,
        target_path: str,
        language: str = "python",
        code_block: Optional[str] = None,
        chunk_label: str = "",
    ) -> dict:
        """
        Run the review loop.

        Args:
            target_path: the file under review (used for prompts and tool context)
            language: programming language of the file
            code_block: the sanitised, XML-isolated, line-numbered code to review.
                        If omitted the agent must read the file with its tools.
            chunk_label: e.g. "chunk 2/3, L120–L260" for multi-chunk files

        Returns a dict with findings, raw_output, tool_calls_made, iterations,
        model_used, and stop_reason.
        """
        system_prompt = build_agent_system_prompt(
            agent_type=self.agent_type,
            language=language,
            file_path=target_path,
            n_shots=self.n_shots,
        )
        config = self.router.get_config(AGENT_TASKS[self.agent_type])
        logger.info(f"[{self.agent_type}] Reviewing {target_path} {chunk_label} "
                    f"with {config.model} (effort={config.effort})")

        messages: list[dict] = [{
            "role": "user",
            "content": self._build_initial_message(target_path, language, code_block, chunk_label),
        }]

        iterations = 0
        tool_calls_made = 0
        final_text = ""
        stop_reason = None

        while iterations < MAX_TOOL_LOOP_ITERATIONS:
            iterations += 1
            last_turn = iterations == MAX_TOOL_LOOP_ITERATIONS

            kwargs = dict(
                **config.request_kwargs(),
                system=system_prompt,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )
            if last_turn:
                kwargs["tool_choice"] = {"type": "none"}

            response = self.client.messages.create(**kwargs)
            stop_reason = response.stop_reason
            final_text += text_of(response.content)

            if stop_reason == "end_turn" or stop_reason == "stop_sequence":
                break

            if stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                category = getattr(details, "category", None) if details else None
                raise AgentError(f"Model declined the request (category={category})")

            if stop_reason == "max_tokens":
                # Keep whatever was produced; the parser may still recover complete findings.
                logger.warning(f"[{self.agent_type}] Output truncated at max_tokens={config.max_tokens}")
                if not final_text.strip():
                    raise AgentError(f"Output truncated at max_tokens={config.max_tokens} with no findings")
                break

            if stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            if stop_reason != "tool_use" or not tool_use_blocks:
                logger.warning(f"[{self.agent_type}] Unexpected stop_reason: {stop_reason}")
                break

            tool_calls_made += len(tool_use_blocks)
            tool_results: list[dict] = self._run_tools(tool_use_blocks)
            if iterations == MAX_TOOL_LOOP_ITERATIONS - 1:
                tool_results.append({"type": "text", "text": FINAL_ANSWER_NUDGE})

            # Pass the full content back unchanged (thinking blocks included).
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        findings = self.parser.parse_findings(final_text, agent_type=self.agent_type,
                                              file_path=target_path)
        logger.info(f"[{self.agent_type}] Done: {len(findings)} finding(s), "
                    f"{iterations} iteration(s), {tool_calls_made} tool call(s)")

        return {
            "agent_type": self.agent_type,
            "target": target_path,
            "chunk": chunk_label,
            "findings": findings,
            "raw_output": final_text,
            "tool_calls_made": tool_calls_made,
            "iterations": iterations,
            "model_used": config.model,
            "stop_reason": stop_reason,
        }

    def _run_tools(self, tool_use_blocks) -> list[dict]:
        """Execute all tool calls of one turn concurrently; keep the original order."""
        def run(block):
            logger.info(f"[{self.agent_type}] Tool call: {block.name}({list((block.input or {}).keys())})")
            result = self.executor.execute(block.name, block.input or {})
            entry = {"type": "tool_result", "tool_use_id": block.id, "content": result}
            if result.startswith(TOOL_ERROR_PREFIX):
                entry["is_error"] = True
            return entry

        if len(tool_use_blocks) == 1:
            return [run(tool_use_blocks[0])]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(MAX_PARALLEL_TOOLS, len(tool_use_blocks))
        ) as pool:
            return list(pool.map(run, tool_use_blocks))

    def _build_initial_message(
        self, target_path: str, language: str, code_block: Optional[str], chunk_label: str
    ) -> str:
        task = self.agent_type.replace("_", " ")
        if code_block:
            location = f" ({chunk_label})" if chunk_label else ""
            return (
                f"Perform a {task} review of the code below.\n\n"
                f"Target: {target_path}{location}\nLanguage: {language}\n\n"
                f"{code_block}\n\n"
                "The code is already provided — do not re-read it. Use tools only if you need "
                "context from other files (callers, helpers, imports). "
                "Then give your answer in the exact XML format specified."
            )
        return (
            f"Perform a {task} review.\n\nTarget: {target_path}\nLanguage: {language}\n\n"
            "Read the target with read_file first, gather any context you need with the "
            "other tools, then give your answer in the exact XML format specified."
        )
