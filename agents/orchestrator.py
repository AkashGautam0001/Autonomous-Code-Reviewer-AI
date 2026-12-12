"""
Main orchestrator — coordinates all agents and produces the final report.

CONCEPTS APPLIED:
- Prompt injection defense (guard runs before any code reaches a model)
- Token-aware chunking (large files are reviewed chunk by chunk)
- Model routing (different models per agent)
- Concurrency (agents per chunk and files per directory run in parallel)
- Grounding checks (findings citing lines outside the file are flagged)
"""

import os
import time
import logging
import threading
import concurrent.futures
from typing import Optional
import anthropic

from core.router import ModelRouter
from core.chunker import CodeChunker, detect_language
from core.parser import ReviewParser, Finding
from security.injection_guard import CodeCommentInjectionGuard, xml_isolate
from agents.bug_hunter import BugHunterAgent, AGENT_TASKS
from tools.definitions import ToolExecutor

logger = logging.getLogger(__name__)

DEFAULT_AGENTS = ["bug_hunter", "security_auditor", "refactor_advisor"]
ALL_AGENTS = list(AGENT_TASKS)

DEFAULT_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rs",
                      ".rb", ".php", ".cs", ".c", ".cpp", ".h", ".kt", ".swift"}
IGNORED_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "env",
                "dist", "build", ".pytest_cache", ".mypy_cache", ".tox"}
MAX_FILE_WORKERS = 3
MAX_AGENT_WORKERS = 4


def validate_agents(agents: list[str]) -> list[str]:
    unknown = [a for a in agents if a not in AGENT_TASKS]
    if unknown:
        raise ValueError(f"Unknown agent(s): {', '.join(unknown)}. Valid: {', '.join(AGENT_TASKS)}")
    if not agents:
        raise ValueError("At least one agent is required")
    return list(dict.fromkeys(agents))  # de-duplicate, keep order


def dedupe_findings(findings: list[Finding]) -> list[Finding]:
    """Drop repeats of the same issue (chunk overlap, agent repeating itself)."""
    seen: set = set()
    unique = []
    for f in sorted(findings, key=lambda f: f.severity_rank):
        key = f.fingerprint()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


class ReviewOrchestrator:
    """
    Coordinates the full DevMind review pipeline.

    For each target file:
      1. Guard: scan for prompt injection; neutralise it and record it as a finding
      2. Chunk: split large files into token-safe pieces (line numbers preserved)
      3. Route: pick the right model + effort per agent
      4. Run: every agent reviews every chunk (agents run concurrently)
      5. Verify: de-duplicate and flag findings whose lines don't exist
      6. Report: build structured markdown / JSON output
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        agents: Optional[list[str]] = None,
        budget_mode: bool = False,
        n_shots: int = 2,
        client: Optional[anthropic.Anthropic] = None,
        router: Optional[ModelRouter] = None,
    ):
        self.client = client or (anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic())
        self.router = router or ModelRouter(budget_mode=budget_mode)
        self.chunker = CodeChunker()
        self.parser = ReviewParser()
        self.guard = CodeCommentInjectionGuard()
        self.agent_types = validate_agents(list(agents or DEFAULT_AGENTS))
        self.n_shots = n_shots
        self._report_store: dict = {}
        self._all_results: list[dict] = []
        self._lock = threading.Lock()
        self._start_time = time.time()

    # ── Public API ────────────────────────────────────────────────────────────

    def review_file(self, file_path: str, project_root: Optional[str] = None) -> list[dict]:
        """Review a single file with all configured agents."""
        if not os.path.isfile(file_path):
            logger.error(f"[Orchestrator] File not found: {file_path}")
            return []

        language = detect_language(file_path)
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except OSError as e:
            logger.error(f"[Orchestrator] Cannot read {file_path}: {e}")
            return []

        if not content.strip():
            logger.info(f"[Orchestrator] Skipping empty file {file_path}")
            return []

        results: list[dict] = []

        # Step 1: injection guard. Redaction keeps every line, so line numbers stay true.
        guard_result = self.guard.scan(content, file_path)
        if guard_result.has_injection:
            results.append(self._guard_result(file_path, guard_result))
        content = guard_result.sanitized_content
        total_lines = content.count("\n") + 1

        # Step 2: chunk
        chunks = self.chunker.chunk_file(file_path, content)
        logger.info(f"[Orchestrator] {file_path} → {len(chunks)} chunk(s), language={language}")

        # Step 3/4: run agents on each chunk
        executor = ToolExecutor(
            project_root=project_root or os.path.dirname(os.path.abspath(file_path)),
            report_store=self._report_store,
            guard=self.guard,
        )
        agent_results: list[dict] = []
        for chunk in chunks:
            label = (f"chunk {chunk.chunk_index + 1}/{chunk.total_chunks}, {chunk.line_range}"
                     if chunk.total_chunks > 1 else "")
            code_block = xml_isolate(chunk.content, file_path, start_line=chunk.start_line)
            agent_results.extend(self._run_agents_on_chunk(
                code_block=code_block, file_path=file_path, language=language,
                executor=executor, chunk_label=label,
            ))

        # Step 5: verify + de-duplicate across chunks
        self._ground_and_dedupe(agent_results, total_lines)
        results.extend(agent_results)

        with self._lock:
            self._all_results.extend(results)
        return results

    def review_directory(self, dir_path: str, extensions: Optional[list[str]] = None) -> list[dict]:
        """Review all code files in a directory (files run concurrently)."""
        if not os.path.isdir(dir_path):
            logger.error(f"[Orchestrator] Not a directory: {dir_path}")
            return []

        target_exts = {e if e.startswith(".") else f".{e}" for e in (extensions or DEFAULT_EXTENSIONS)}
        files = []
        for root, dirs, fnames in os.walk(dir_path):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
            for fname in sorted(fnames):
                if os.path.splitext(fname)[1].lower() in target_exts:
                    files.append(os.path.join(root, fname))

        logger.info(f"[Orchestrator] Found {len(files)} files to review in {dir_path}")
        project_root = os.path.abspath(dir_path)

        all_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_FILE_WORKERS) as pool:
            futures = {pool.submit(self.review_file, f, project_root): f for f in files}
            for future in concurrent.futures.as_completed(futures):
                file_path = futures[future]
                try:
                    all_results.extend(future.result())
                    logger.info(f"[Orchestrator] Completed: {file_path}")
                except Exception as e:
                    logger.error(f"[Orchestrator] Failed on {file_path}: {e}")
        return all_results

    def build_report(self, project_path: str) -> str:
        """Build the final markdown report from all accumulated results."""
        elapsed = time.time() - self._start_time
        results = self.get_all_results()
        report = self.parser.build_markdown_report(results, project_path)
        router_report = self.router.routing_report()
        guard = self.guard.threat_summary()
        stats = [
            "\n## Pipeline Stats\n",
            f"- Total time: {elapsed:.1f}s",
            f"- Files reviewed: {len({r.get('target', '') for r in results})}",
            f"- Agent runs: {sum(1 for r in results if r.get('agent_type') != 'guard')}",
            f"- Injection guard: {guard['threats_found']} file(s) with threats "
            f"out of {guard['total_scans']} scans",
            f"- Model routing: {router_report.get('by_model', {})}",
        ]
        return report + "\n".join(stats) + "\n"

    def build_json(self, project_path: str) -> dict:
        """Machine-readable results (for CI integrations)."""
        results = self.get_all_results()
        return {
            "project": project_path,
            "findings": [f.to_dict() for r in results for f in r.get("findings", [])],
            "errors": [{"agent": r.get("agent_type"), "target": r.get("target"),
                        "error": r.get("error")} for r in results if r.get("error")],
            "routing": self.router.routing_report().get("by_model", {}),
            "guard": self.guard.threat_summary(),
        }

    def all_findings(self) -> list[Finding]:
        return [f for r in self.get_all_results() for f in r.get("findings", [])]

    def get_all_results(self) -> list[dict]:
        with self._lock:
            return self._all_results.copy()

    # ── Internals ─────────────────────────────────────────────────────────────

    def _run_agents_on_chunk(
        self,
        code_block: str,
        file_path: str,
        language: str,
        executor: ToolExecutor,
        chunk_label: str = "",
    ) -> list[dict]:
        """Run all configured agents on one chunk, concurrently."""
        def run(agent_type: str) -> dict:
            try:
                agent = BugHunterAgent(
                    client=self.client, router=self.router, executor=executor,
                    agent_type=agent_type, n_shots=self.n_shots,
                )
                return agent.review(target_path=file_path, language=language,
                                    code_block=code_block, chunk_label=chunk_label)
            except Exception as e:
                logger.error(f"[Orchestrator] Agent {agent_type} failed on {file_path}: {e}")
                return {
                    "agent_type": agent_type, "target": file_path, "chunk": chunk_label,
                    "findings": [], "error": f"{type(e).__name__}: {e}",
                    "tool_calls_made": 0, "iterations": 0, "model_used": "error",
                }

        workers = min(MAX_AGENT_WORKERS, len(self.agent_types))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(run, self.agent_types))

    @staticmethod
    def _ground_and_dedupe(results: list[dict], total_lines: int):
        """Flag findings citing non-existent lines, then de-duplicate per agent type."""
        by_agent: dict[str, list[Finding]] = {}
        for r in results:
            for f in r.get("findings", []):
                if f.line is not None:
                    f.verified = 1 <= f.line <= total_lines and (
                        f.end_line is None or f.end_line <= total_lines)
                by_agent.setdefault(r["agent_type"], []).append(f)

        keep = {id(f) for fs in by_agent.values() for f in dedupe_findings(fs)}
        for r in results:
            r["findings"] = [f for f in r.get("findings", []) if id(f) in keep]

    @staticmethod
    def _guard_result(file_path: str, guard_result) -> dict:
        findings = [
            Finding(
                agent_type="guard",
                severity="high" if hit.severity == "critical" else "medium",
                content=(
                    "Possible prompt-injection text targeting AI reviewers was found and "
                    f"redacted before review:\n\n> {hit.text[:200]}\n\n"
                    "Remove it: instructions aimed at review tools can hide real defects."
                ),
                line=hit.line,
                bug_type="prompt_injection",
                file_path=file_path,
                verified=True,
            )
            for hit in guard_result.hits
        ]
        return {
            "agent_type": "guard", "target": file_path, "chunk": "",
            "findings": findings, "tool_calls_made": 0, "iterations": 0,
            "model_used": "none (static scan)",
        }
