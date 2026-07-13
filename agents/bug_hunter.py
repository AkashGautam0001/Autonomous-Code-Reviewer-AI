"""
agents/bug_hunter.py
━━━━━━━━━━━━━━━━━━━
The core review agent. Runs the full tool-use loop to autonomously:
  1. List the target directory
  2. Read relevant files
  3. Search for patterns
  4. Analyse imports
  5. Write structured findings

CONCEPTS APPLIED:
- Tool-use loop (LLM decides → calls tool → receives result → continues)
- Parallel tool calls (where the model fires multiple reads at once)
- Chain-of-thought (<thinking> block before each finding)
- Role prompting (senior engineer persona)
- Stop sequences (delimit end of findings section)
- Message roles (full conversation managed via ContextManager)
"""

import logging
import json
from typing import Optional
import anthropic

from core.router import ModelRouter, TaskType
from core.parser import ReviewParser
from tools.definitions import TOOL_SCHEMAS, ToolExecutor
from prompts.all_prompts import build_agent_system_prompt
from memory.context_manager import ContextManager

logger = logging.getLogger(__name__)

MAX_TOOL_LOOP_ITERATIONS = 20   # prevent infinite loops


class BugHunterAgent:
    """
    Autonomous bug-hunting agent. Runs a multi-turn tool-use loop
    until it has fully reviewed the target file(s) and written its report.

    CONCEPT APPLIED: Tool-use loop — LLM decides, calls tool, receives result, continues.
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        router: ModelRouter,
        executor: ToolExecutor,
        agent_type: str = "bug_hunter",
        n_shots: int = 2,
    ):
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
        context_manager: Optional[ContextManager] = None,
    ) -> dict:
        """
        Run the full autonomous review loop for a file or directory.

        Returns a dict with:
          - findings: list of parsed bug/security/etc findings
          - raw_output: the model's final text
          - tool_calls_made: count of tools invoked
          - iterations: number of loop turns
        """
        system_prompt = build_agent_system_prompt(
            agent_type=self.agent_type,
            language=language,
            file_path=target_path,
            n_shots=self.n_shots,
        )

        # Task type → model + temperature
        task_map = {
            "bug_hunter": TaskType.BUG_DETECTION,
            "security_auditor": TaskType.SECURITY_AUDIT,
            "refactor_advisor": TaskType.REFACTOR_ADVICE,
            "test_writer": TaskType.TEST_GENERATION,
            "architect": TaskType.ARCHITECTURE_ANALYSIS,
        }
        task = task_map.get(self.agent_type, TaskType.BUG_DETECTION)
        config = self.router.get_config(task)

        logger.info(f"[{self.agent_type}] Starting review of {target_path} "
                    f"using {config.model} (temp={config.temperature})")

        # Initial user message — kick off the loop
        initial_message = self._build_initial_message(target_path, language)

        # Use context manager if provided, otherwise fresh messages
        if context_manager:
            context_manager.add_turn("user", initial_message)
            messages = context_manager.get_messages()
        else:
            messages = [{"role": "user", "content": initial_message}]

        # ── THE TOOL-USE LOOP ─────────────────────────────────────────────────
        iterations = 0
        tool_calls_made = 0
        final_text = ""

        while iterations < MAX_TOOL_LOOP_ITERATIONS:
            iterations += 1

            response = self.client.messages.create(
                model=config.model,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                system=system_prompt,
                tools=TOOL_SCHEMAS,
                stop_sequences=["</findings>", "</security_findings>",
                                "</refactor_suggestions>", "</test_suite>",
                                "</architecture_analysis>"],
                messages=messages,
            )

            logger.debug(f"[{self.agent_type}] Iteration {iterations}: "
                        f"stop_reason={response.stop_reason}, "
                        f"blocks={len(response.content)}")

            # Collect all tool_use blocks from this response
            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            text_blocks = [b for b in response.content if b.type == "text"]

            # Accumulate text output
            for block in text_blocks:
                final_text += block.text

            # Check stop condition
            if response.stop_reason == "end_turn" or response.stop_reason == "stop_sequence":
                # Add stop sequence back if it was consumed
                if response.stop_reason == "stop_sequence":
                    final_text += response.stop_sequence or ""
                logger.info(f"[{self.agent_type}] Loop complete after {iterations} iterations, "
                           f"{tool_calls_made} tool calls")
                break

            if response.stop_reason != "tool_use" or not tool_use_blocks:
                logger.warning(f"[{self.agent_type}] Unexpected stop_reason: {response.stop_reason}")
                break

            # ── PARALLEL TOOL EXECUTION ───────────────────────────────────────
            # CONCEPT APPLIED: Parallel vs sequential tool calls
            # The model may request multiple tool calls in one response — run them all
            tool_results = []

            for tool_block in tool_use_blocks:
                tool_name = tool_block.name
                tool_input = tool_block.input
                tool_use_id = tool_block.id
                tool_calls_made += 1

                logger.info(f"[{self.agent_type}] Tool call: {tool_name}({list(tool_input.keys())})")

                result_text = self.executor.execute(tool_name, tool_input)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": result_text,
                })

            # Append assistant response + tool results to messages
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

            # Update context manager
            if context_manager:
                context_manager.add_turn("assistant", str(response.content))
                context_manager.add_turn("user", str(tool_results))

        else:
            logger.warning(f"[{self.agent_type}] Hit max iterations ({MAX_TOOL_LOOP_ITERATIONS})")

        # Parse structured output
        findings = self.parser.parse_findings(final_text, agent_type=self.agent_type)

        return {
            "agent_type": self.agent_type,
            "target": target_path,
            "findings": findings,
            "raw_output": final_text,
            "tool_calls_made": tool_calls_made,
            "iterations": iterations,
            "model_used": config.model,
        }

    def _build_initial_message(self, target_path: str, language: str) -> str:
        return f"""Please review the following for {self.agent_type.replace('_', ' ')}:

Target: {target_path}
Language: {language}

Start by:
1. Using list_directory to understand the file structure (if reviewing a directory)
2. Using read_file to read the target code
3. Using analyse_imports to understand dependencies
4. Using search_in_files to look for specific patterns if needed

Then use write_review_section to save your findings, and produce your structured
findings in the exact XML format specified.

Begin now — use your tools to read the code before analysing it."""
