"""
Intelligent model router — picks Haiku, Sonnet, or Opus
based on task complexity, cost sensitivity, and latency requirements.

CONCEPT APPLIED: Model families — when to pick Haiku vs Sonnet vs Opus.
Also applies: Temperature control per task type.
"""

from dataclasses import dataclass
from enum import Enum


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


@dataclass
class ModelConfig:
    model: str
    temperature: float
    max_tokens: int
    task_type: TaskType
    reasoning: str  # why this model was chosen


# Model routing table
_ROUTING_TABLE: dict[TaskType, ModelConfig] = {
    # ── Haiku tasks ──────────────────────────────────────────────────────────
    TaskType.CLASSIFY_LANGUAGE: ModelConfig(
        model="claude-haiku-4-5-20251001",
        temperature=0.0,
        max_tokens=50,
        task_type=TaskType.CLASSIFY_LANGUAGE,
        reasoning="Single-token classification — Haiku is 10× cheaper and just as accurate",
    ),
    TaskType.CLASSIFY_SEVERITY: ModelConfig(
        model="claude-haiku-4-5-20251001",
        temperature=0.0,
        max_tokens=100,
        task_type=TaskType.CLASSIFY_SEVERITY,
        reasoning="Label assignment from a fixed set — Haiku handles this perfectly",
    ),
    TaskType.ROUTE_TO_AGENT: ModelConfig(
        model="claude-haiku-4-5-20251001",
        temperature=0.0,
        max_tokens=100,
        task_type=TaskType.ROUTE_TO_AGENT,
        reasoning="Routing decision — fast, binary, needs no creativity",
    ),
    TaskType.SUMMARISE_CHUNK: ModelConfig(
        model="claude-haiku-4-5-20251001",
        temperature=0.3,
        max_tokens=200,
        task_type=TaskType.SUMMARISE_CHUNK,
        reasoning="Brief summary for context injection — Haiku sufficient, lower temp for consistency",
    ),
    TaskType.INJECTION_CHECK: ModelConfig(
        model="claude-haiku-4-5-20251001",
        temperature=0.0,
        max_tokens=80,
        task_type=TaskType.INJECTION_CHECK,
        reasoning="Binary safety classification — speed critical, Haiku fast enough",
    ),
    # ── Sonnet tasks ─────────────────────────────────────────────────────────
    TaskType.BUG_DETECTION: ModelConfig(
        model="claude-sonnet-4-6",
        temperature=0.0,
        max_tokens=2048,
        task_type=TaskType.BUG_DETECTION,
        reasoning="Requires deep code understanding + CoT reasoning. temp=0 for deterministic bugs",
    ),
    TaskType.SECURITY_AUDIT: ModelConfig(
        model="claude-sonnet-4-6",
        temperature=0.0,
        max_tokens=2048,
        task_type=TaskType.SECURITY_AUDIT,
        reasoning="Security findings must be consistent and reproducible. temp=0 essential",
    ),
    TaskType.REFACTOR_ADVICE: ModelConfig(
        model="claude-sonnet-4-6",
        temperature=0.4,
        max_tokens=2048,
        task_type=TaskType.REFACTOR_ADVICE,
        reasoning="Needs creativity for better solutions. temp=0.4 balanced for quality suggestions",
    ),
    TaskType.TEST_GENERATION: ModelConfig(
        model="claude-sonnet-4-6",
        temperature=0.2,
        max_tokens=3000,
        task_type=TaskType.TEST_GENERATION,
        reasoning="Code must be correct (low temp) but test cases need variety (slightly above 0)",
    ),
    TaskType.HALLUCINATION_CHECK: ModelConfig(
        model="claude-haiku-4-5-20251001",
        temperature=0.0,
        max_tokens=512,
        task_type=TaskType.HALLUCINATION_CHECK,
        reasoning="Fact-checking against provided code — binary pass/fail, Haiku sufficient",
    ),
    TaskType.EXPLAIN_CODE: ModelConfig(
        model="claude-sonnet-4-6",
        temperature=0.5,
        max_tokens=1500,
        task_type=TaskType.EXPLAIN_CODE,
        reasoning="Explanation benefits from natural language quality. temp=0.5 for readable prose",
    ),
    TaskType.PROMPT_OPTIMIZE: ModelConfig(
        model="claude-sonnet-4-6",
        temperature=0.6,
        max_tokens=1000,
        task_type=TaskType.PROMPT_OPTIMIZE,
        reasoning="Prompt improvement needs creative thinking about phrasing",
    ),
    # ── Opus tasks ────────────────────────────────────────────────────────────
    TaskType.ARCHITECTURE_ANALYSIS: ModelConfig(
        model="claude-opus-4-6",
        temperature=0.3,
        max_tokens=4096,
        task_type=TaskType.ARCHITECTURE_ANALYSIS,
        reasoning="Full codebase reasoning across many files — Opus for maximum comprehension",
    ),
    TaskType.MULTI_FILE_REASONING: ModelConfig(
        model="claude-opus-4-6",
        temperature=0.1,
        max_tokens=4096,
        task_type=TaskType.MULTI_FILE_REASONING,
        reasoning="Cross-file dependency analysis requires deepest reasoning capability",
    ),
    TaskType.SECURITY_DEEP_AUDIT: ModelConfig(
        model="claude-opus-4-6",
        temperature=0.0,
        max_tokens=4096,
        task_type=TaskType.SECURITY_DEEP_AUDIT,
        reasoning="Critical security findings — worth the cost for maximum accuracy",
    ),
    TaskType.REFACTOR_LARGE_SYSTEM: ModelConfig(
        model="claude-opus-4-6",
        temperature=0.4,
        max_tokens=4096,
        task_type=TaskType.REFACTOR_LARGE_SYSTEM,
        reasoning="System-level refactoring needs holistic understanding only Opus provides",
    ),
}


class ModelRouter:
    """Routes tasks to the optimal model based on complexity and requirements."""

    def __init__(self, force_model: str | None = None, budget_mode: bool = False):
        """
        Args:
            force_model: Override all routing — use this specific model for everything
            budget_mode: Downgrade all Sonnet→Haiku, Opus→Sonnet (for cost reduction)
        """
        self.force_model = force_model
        self.budget_mode = budget_mode
        self._routing_log: list[dict] = []

    def get_config(self, task: TaskType) -> ModelConfig:
        """Get the optimal ModelConfig for a given task."""
        config = _ROUTING_TABLE.get(task)
        if not config:
            # Default fallback
            config = ModelConfig(
                model="claude-sonnet-4-6",
                temperature=0.3,
                max_tokens=1024,
                task_type=task,
                reasoning="Default fallback — task not in routing table",
            )

        # Apply overrides
        if self.force_model:
            config = ModelConfig(
                model=self.force_model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                task_type=task,
                reasoning=f"Force override: {self.force_model}",
            )
        elif self.budget_mode:
            downgrade = {
                "claude-opus-4-6": "claude-sonnet-4-6",
                "claude-sonnet-4-6": "claude-haiku-4-5-20251001",
            }
            new_model = downgrade.get(config.model, config.model)
            config = ModelConfig(
                model=new_model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                task_type=task,
                reasoning=f"Budget mode downgrade: {config.model} → {new_model}",
            )

        self._routing_log.append(
            {
                "task": task.value,
                "model": config.model,
                "reasoning": config.reasoning,
            }
        )
        return config

    def routing_report(self) -> dict:
        """Summary of all routing decisions made."""
        by_model: dict[str, int] = {}
        for entry in self._routing_log:
            m = entry["model"]
            by_model[m] = by_model.get(m, 0) + 1
        return {
            "total_tasks_routed": len(self._routing_log),
            "by_model": by_model,
            "log": self._routing_log[-10:],  # last 10 for display
        }
