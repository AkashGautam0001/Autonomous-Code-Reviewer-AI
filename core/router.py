"""
Intelligent model router — picks Haiku, Sonnet, or Opus
based on task complexity, cost sensitivity, and latency requirements.

CONCEPT APPLIED: Model families — when to pick Haiku vs Sonnet vs Opus.
Also applies: per-task reasoning effort.

Note on sampling: the current Claude models (5.5 generation) think adaptively
and reject non-default `temperature` / `top_p` / `top_k`. Depth and cost are
controlled with `output_config.effort` instead, so that is what we route on.
"""

from dataclasses import dataclass, replace
from enum import Enum

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


class TaskType(Enum):
    # Haiku tasks — fast, cheap, simple
    CLASSIFY_LANGUAGE = "classify_language"
    CLASSIFY_SEVERITY = "classify_severity"
    ROUTE_TO_AGENT = "route_to_agent"
    SUMMARISE_CHUNK = "summarise_chunk"
    INJECTION_CHECK = "injection_check"
    COUNT_TOKENS = "count_tokens"

    # Sonnet tasks — balanced, most production work
    BUG_DETECTION = "bug_detection"
    SECURITY_AUDIT = "security_audit"
    REFACTOR_ADVICE = "refactor_advice"
    TEST_GENERATION = "test_generation"
    HALLUCINATION_CHECK = "hallucination_check"
    EXPLAIN_CODE = "explain_code"
    PROMPT_OPTIMIZE = "prompt_optimize"

    # Opus tasks — complex, high-value, worth the cost
    ARCHITECTURE_ANALYSIS = "architecture_analysis"
    MULTI_FILE_REASONING = "multi_file_reasoning"
    SECURITY_DEEP_AUDIT = "security_deep_audit"
    REFACTOR_LARGE_SYSTEM = "refactor_large_system"


@dataclass(frozen=True)
class ModelConfig:
    model: str
    effort: str          # output_config.effort: low | medium | high | xhigh | max
    max_tokens: int      # includes thinking tokens — keep generous for review tasks
    task_type: TaskType
    reasoning: str       # why this model was chosen

    def request_kwargs(self) -> dict:
        """Keyword arguments for client.messages.create()."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
        }


def _cfg(model, effort, max_tokens, task, reasoning) -> ModelConfig:
    return ModelConfig(model=model, effort=effort, max_tokens=max_tokens,
                       task_type=task, reasoning=reasoning)


# Model routing table
_ROUTING_TABLE: dict[TaskType, ModelConfig] = {
    # ── Haiku tasks ──────────────────────────────────────────────────────────
    TaskType.CLASSIFY_LANGUAGE: _cfg(HAIKU, "low", 2048, TaskType.CLASSIFY_LANGUAGE,
        "Single-label classification — Haiku is far cheaper and just as accurate"),
    TaskType.CLASSIFY_SEVERITY: _cfg(HAIKU, "low", 2048, TaskType.CLASSIFY_SEVERITY,
        "Label assignment from a fixed set — Haiku handles this well"),
    TaskType.ROUTE_TO_AGENT: _cfg(HAIKU, "low", 2048, TaskType.ROUTE_TO_AGENT,
        "Routing decision — fast, needs no deep reasoning"),
    TaskType.SUMMARISE_CHUNK: _cfg(HAIKU, "low", 2048, TaskType.SUMMARISE_CHUNK,
        "Brief summary for context injection — Haiku sufficient"),
    TaskType.INJECTION_CHECK: _cfg(HAIKU, "low", 2048, TaskType.INJECTION_CHECK,
        "Binary safety classification — speed critical"),
    TaskType.COUNT_TOKENS: _cfg(HAIKU, "low", 1024, TaskType.COUNT_TOKENS,
        "Token accounting — use the count_tokens endpoint; Haiku as nominal model"),
    # ── Sonnet tasks ─────────────────────────────────────────────────────────
    TaskType.BUG_DETECTION: _cfg(SONNET, "high", 16000, TaskType.BUG_DETECTION,
        "Deep code understanding with careful reasoning — high effort finds subtle bugs"),
    TaskType.SECURITY_AUDIT: _cfg(SONNET, "high", 16000, TaskType.SECURITY_AUDIT,
        "Exploit-path reasoning must be thorough — high effort"),
    TaskType.REFACTOR_ADVICE: _cfg(SONNET, "medium", 16000, TaskType.REFACTOR_ADVICE,
        "Design suggestions — medium effort balances quality and cost"),
    TaskType.TEST_GENERATION: _cfg(SONNET, "medium", 16000, TaskType.TEST_GENERATION,
        "Test code must be correct and runnable; long outputs need room"),
    TaskType.HALLUCINATION_CHECK: _cfg(HAIKU, "low", 4096, TaskType.HALLUCINATION_CHECK,
        "Fact-checking findings against provided code — Haiku sufficient"),
    TaskType.EXPLAIN_CODE: _cfg(SONNET, "low", 8000, TaskType.EXPLAIN_CODE,
        "Readable prose explanation — low effort is enough"),
    TaskType.PROMPT_OPTIMIZE: _cfg(SONNET, "medium", 8000, TaskType.PROMPT_OPTIMIZE,
        "Prompt diagnosis needs moderate reasoning"),
    # ── Opus tasks ────────────────────────────────────────────────────────────
    TaskType.ARCHITECTURE_ANALYSIS: _cfg(OPUS, "high", 16000, TaskType.ARCHITECTURE_ANALYSIS,
        "Codebase-wide reasoning across many files — Opus for maximum comprehension"),
    TaskType.MULTI_FILE_REASONING: _cfg(OPUS, "high", 16000, TaskType.MULTI_FILE_REASONING,
        "Cross-file dependency analysis requires the deepest reasoning"),
    TaskType.SECURITY_DEEP_AUDIT: _cfg(OPUS, "high", 16000, TaskType.SECURITY_DEEP_AUDIT,
        "Critical security findings — worth the cost for maximum accuracy"),
    TaskType.REFACTOR_LARGE_SYSTEM: _cfg(OPUS, "high", 16000, TaskType.REFACTOR_LARGE_SYSTEM,
        "System-level refactoring needs holistic understanding"),
}

_BUDGET_DOWNGRADE = {OPUS: SONNET, SONNET: HAIKU}


class ModelRouter:
    """Routes tasks to the optimal model based on complexity and requirements."""

    def __init__(self, force_model: str | None = None, budget_mode: bool = False):
        """
        Args:
            force_model: Override all routing — use this specific model for everything
            budget_mode: Downgrade Opus→Sonnet and Sonnet→Haiku (for cost reduction)
        """
        self.force_model = force_model
        self.budget_mode = budget_mode
        self._routing_log: list[dict] = []

    def get_config(self, task: TaskType) -> ModelConfig:
        """Get the optimal ModelConfig for a given task."""
        config = _ROUTING_TABLE.get(task) or _cfg(
            SONNET, "medium", 8000, task, "Default fallback — task not in routing table"
        )

        if self.force_model:
            config = replace(config, model=self.force_model,
                             reasoning=f"Force override: {self.force_model}")
        elif self.budget_mode and config.model in _BUDGET_DOWNGRADE:
            new_model = _BUDGET_DOWNGRADE[config.model]
            config = replace(config, model=new_model,
                             reasoning=f"Budget mode downgrade: {config.model} → {new_model}")

        self._routing_log.append(
            {"task": task.value, "model": config.model, "reasoning": config.reasoning}
        )
        return config

    def routing_report(self) -> dict:
        """Summary of all routing decisions made."""
        by_model: dict[str, int] = {}
        for entry in self._routing_log:
            by_model[entry["model"]] = by_model.get(entry["model"], 0) + 1
        return {
            "total_tasks_routed": len(self._routing_log),
            "by_model": by_model,
            "log": self._routing_log[-10:],  # last 10 for display
        }
