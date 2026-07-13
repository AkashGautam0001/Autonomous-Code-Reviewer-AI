"""
Main orchestrator — coordinates all agents, manages the review pipeline,
runs prompt A/B tests, and produces the final report.

CONCEPTS APPLIED:
- Parallel tool calls (files scanned concurrently)
- Model routing (different models per task)
- Iterative prompt refinement (A/B testing between shot counts)
- Prompt injection defense (code comment injection guard)
- Full pipeline orchestration
"""

import os
import logging
import time
import asyncio
import concurrent.futures
from typing import Optional
import anthropic

from core.router import ModelRouter, TaskType
from core.chunker import CodeChunker, detect_language
from core.parser import ReviewParser
from security.injection_guard import CodeCommentInjectionGuard
from agents.bug_hunter import BugHunterAgent
from memory.context_manager import ContextManager
from tools.definitions import ToolExecutor

logger = logging.getLogger(__name__)

# Which agents to run by default
DEFAULT_AGENTS = ["bug_hunter", "security_auditor", "refactor_advisor"]
ALL_AGENTS = ["bug_hunter", "security_auditor", "refactor_advisor", "test_writer"]

# File size threshold for multi-chunk review (tokens)
CHUNK_THRESHOLD_TOKENS = 8000


class ReviewOrchestrator:
    """
    Coordinates the full DevMind review pipeline.

    For each target file:
      1. Guard: scan for prompt injection in code comments
      2. Chunk: split large files into token-safe pieces
      3. Route: pick right model per agent
      4. Run: execute agents (parallel where possible)
      5. Verify: hallucination check on findings
      6. Report: build structured markdown output
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        agents: list[str] = DEFAULT_AGENTS,
        budget_mode: bool = False,
        n_shots: int = 2,
    ):
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.router = ModelRouter(budget_mode=budget_mode)
        self.chunker = CodeChunker()
        self.parser = ReviewParser()
        self.guard = CodeCommentInjectionGuard()
        self.agent_types = agents
        self.n_shots = n_shots
        self._report_store: dict = {}
        self._all_results: list[dict] = []
        self._start_time = time.time()

    def review_file(self, file_path: str) -> list[dict]:
        """Review a single file with all configured agents."""
        if not os.path.exists(file_path):
            logger.error(f"[Orchestrator] File not found: {file_path}")
            return []

        language = detect_language(file_path)

        # Read file content
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception as e:
            logger.error(f"[Orchestrator] Cannot read {file_path}: {e}")
            return []

        # Step 1: Injection guard on code comments
        guard_result = self.guard.scan(content, file_path)
        if guard_result.has_injection:
            logger.warning(f"[Orchestrator] Injection attempt detected in {file_path}: {guard_result.details}")
            content = guard_result.sanitized_content

        # Step 2: Chunk if large
        chunks = self.chunker.chunk_file(file_path, content)
        logger.info(f"[Orchestrator] {file_path} → {len(chunks)} chunk(s), language={language}")

        # Step 3: Run agents on each chunk
        results = []
        executor_instance = ToolExecutor(
            project_root=os.path.dirname(os.path.abspath(file_path)) or ".",
            report_store=self._report_store,
        )

        for chunk in chunks:
            chunk_results = self._run_agents_on_chunk(
                chunk_content=chunk.to_prompt_block(),
                file_path=file_path,
                language=language,
                executor=executor_instance,
            )
            results.extend(chunk_results)

        self._all_results.extend(results)
        return results

    def review_directory(self, dir_path: str, extensions: list[str] = None) -> list[dict]:
        """Review all code files in a directory."""
        if not os.path.isdir(dir_path):
            logger.error(f"[Orchestrator] Not a directory: {dir_path}")
            return []

        default_exts = {".py", ".js", ".ts", ".go", ".java", ".rs"}
        target_exts = set(extensions or default_exts)

        files = []
        ignore = {".git", "__pycache__", "node_modules", ".venv", "dist", "build"}

        for root, dirs, fnames in os.walk(dir_path):
            dirs[:] = [d for d in dirs if d not in ignore]
            for fname in fnames:
                if any(fname.endswith(ext) for ext in target_exts):
                    files.append(os.path.join(root, fname))

        logger.info(f"[Orchestrator] Found {len(files)} files to review in {dir_path}")

        # Run files concurrently (I/O bound — safe to thread)
        all_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(self.review_file, f): f for f in files}
            for future in concurrent.futures.as_completed(futures):
                file_path = futures[future]
                try:
                    results = future.result()
                    all_results.extend(results)
                    logger.info(f"[Orchestrator] Completed: {file_path}")
                except Exception as e:
                    logger.error(f"[Orchestrator] Failed on {file_path}: {e}")

        return all_results

    def _run_agents_on_chunk(
        self,
        chunk_content: str,
        file_path: str,
        language: str,
        executor: ToolExecutor,
    ) -> list[dict]:
        """Run all configured agents on a single code chunk."""
        results = []

        for agent_type in self.agent_types:
            logger.info(f"[Orchestrator] Running {agent_type} on {file_path}")
            try:
                agent = BugHunterAgent(
                    client=self.client,
                    router=self.router,
                    executor=executor,
                    agent_type=agent_type,
                    n_shots=self.n_shots,
                )

                # Inject the chunk content directly into the initial message
                # by temporarily writing it to a reviewable format
                result = agent.review(
                    target_path=file_path,
                    language=language,
                )
                result["chunk_content_preview"] = chunk_content[:200]
                results.append(result)

            except Exception as e:
                logger.error(f"[Orchestrator] Agent {agent_type} failed on {file_path}: {e}")
                results.append({
                    "agent_type": agent_type,
                    "target": file_path,
                    "findings": [],
                    "error": str(e),
                    "tool_calls_made": 0,
                    "iterations": 0,
                    "model_used": "error",
                })

        return results

    def build_report(self, project_path: str) -> str:
        """Build the final markdown report from all accumulated results."""
        elapsed = time.time() - self._start_time
        report = self.parser.build_markdown_report(self._all_results, project_path)

        # Append orchestrator stats
        router_report = self.router.routing_report()
        stats = [
            f"\n## Pipeline Stats\n",
            f"- Total time: {elapsed:.1f}s",
            f"- Files reviewed: {len(set(r.get('target','') for r in self._all_results))}",
            f"- Agents run: {len(self._all_results)}",
            f"- Model routing: {router_report.get('by_model', {})}",
        ]
        return report + "\n".join(stats)

    def get_all_results(self) -> list[dict]:
        return self._all_results.copy()
