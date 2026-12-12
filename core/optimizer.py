"""
core/optimizer.py
━━━━━━━━━━━━━━━━
Prompt A/B testing and iterative refinement system.

CONCEPT APPLIED: Iterative prompt refinement — how to debug a bad prompt systematically.
Records review quality scores, runs A/B tests between prompt variants,
and uses an LLM to diagnose failure patterns and suggest improvements.
"""

import re
import time
import logging
import random
from dataclasses import dataclass, field
from typing import Optional
import anthropic

from core.router import ModelRouter, TaskType

logger = logging.getLogger(__name__)


@dataclass
class PromptVariant:
    variant_id: str
    description: str
    n_shots: int
    extra_instructions: str = ""
    scores: list[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def avg_score(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0

    @property
    def sample_count(self) -> int:
        return len(self.scores)

    @property
    def is_significant(self) -> bool:
        return self.sample_count >= 5

    def to_dict(self) -> dict:
        return {
            "variant_id": self.variant_id,
            "description": self.description,
            "n_shots": self.n_shots,
            "avg_score": round(self.avg_score, 1),
            "sample_count": self.sample_count,
            "is_significant": self.is_significant,
        }


@dataclass
class ReviewFeedback:
    """Human or automated feedback on a review result."""
    agent_type: str
    target_file: str
    n_shots_used: int
    finding_count: int
    false_positives: int     # reported bugs that weren't real
    false_negatives: int     # real bugs that were missed (estimated)
    quality_score: float     # 0-100, human or heuristic rating
    issues: list[str]        # specific problems noted
    timestamp: float = field(default_factory=time.time)


class PromptOptimizer:
    """
    Tracks prompt performance across review runs and suggests improvements.

    Implements the full iterative refinement cycle:
      Observe → Diagnose failure mode → Hypothesize fix → A/B test → Measure → Refine
    """

    def __init__(self, client: anthropic.Anthropic, router: Optional[ModelRouter] = None):
        self.client = client
        self.router = router or ModelRouter()
        self._feedback_log: list[ReviewFeedback] = []
        self._ab_tests: dict[str, tuple[PromptVariant, PromptVariant]] = {}
        self._refinement_history: list[dict] = []

    def record_feedback(self, feedback: ReviewFeedback):
        """Log feedback on a completed review."""
        self._feedback_log.append(feedback)
        logger.info(
            f"[Optimizer] Feedback recorded: agent={feedback.agent_type} "
            f"score={feedback.quality_score:.0f}/100 "
            f"fp={feedback.false_positives} fn={feedback.false_negatives}"
        )

        # Auto-update any active A/B test for this agent
        test = self._ab_tests.get(feedback.agent_type)
        if test:
            # Assign to whichever variant was used (by n_shots count); ignore feedback
            # from runs that used neither variant instead of polluting variant B.
            for variant in test:
                if feedback.n_shots_used == variant.n_shots:
                    variant.scores.append(feedback.quality_score)
                    break

    def create_ab_test(
        self,
        agent_type: str,
        n_shots_a: int,
        n_shots_b: int,
        desc_a: str = "",
        desc_b: str = "",
    ) -> tuple[PromptVariant, PromptVariant]:
        """Create an A/B test between two shot counts for an agent type."""
        variant_a = PromptVariant(
            variant_id=f"{agent_type}_A",
            description=desc_a or f"{n_shots_a}-shot",
            n_shots=n_shots_a,
        )
        variant_b = PromptVariant(
            variant_id=f"{agent_type}_B",
            description=desc_b or f"{n_shots_b}-shot",
            n_shots=n_shots_b,
        )
        self._ab_tests[agent_type] = (variant_a, variant_b)
        logger.info(f"[Optimizer] A/B test created for {agent_type}: "
                   f"{n_shots_a}-shot vs {n_shots_b}-shot")
        return variant_a, variant_b

    def get_ab_n_shots(self, agent_type: str, default: int = 2) -> int:
        """Return the n_shots to use for this request (50/50 A/B assignment)."""
        test = self._ab_tests.get(agent_type)
        if not test:
            return default
        variant_a, variant_b = test
        chosen = random.choice([variant_a, variant_b])
        return chosen.n_shots

    def ab_status(self, agent_type: str) -> Optional[dict]:
        """Current A/B test status for an agent type."""
        test = self._ab_tests.get(agent_type)
        if not test:
            return None
        variant_a, variant_b = test
        winner = None
        if variant_a.is_significant and variant_b.is_significant:
            winner = variant_a if variant_a.avg_score >= variant_b.avg_score else variant_b
        return {
            "agent_type": agent_type,
            "variant_a": variant_a.to_dict(),
            "variant_b": variant_b.to_dict(),
            "winner": winner.variant_id if winner else "undecided (need 5+ samples each)",
        }

    def analyse_and_suggest_refinement(
        self,
        agent_type: str,
        current_prompt_excerpt: str,
    ) -> dict:
        """
        Analyse recent failures and produce a targeted prompt improvement.
        Uses LLM to diagnose root cause — the iterative refinement loop.

        CONCEPT APPLIED: Iterative prompt refinement — how to debug a bad prompt.
        """
        recent = [f for f in self._feedback_log
                  if f.agent_type == agent_type and f.quality_score < 70][-10:]

        if not recent:
            return {"message": f"No failures recorded for {agent_type} yet."}

        avg = sum(f.quality_score for f in recent) / len(recent)
        all_issues = []
        for fb in recent:
            all_issues.extend(fb.issues)

        issue_summary = "\n".join(f"- {i}" for i in all_issues[:15]) or "No specific issues logged"

        refinement_prompt = f"""You are a prompt engineering expert analysing failures in an AI code review system.

<failure_data>
  <agent_type>{agent_type}</agent_type>
  <samples_analysed>{len(recent)}</samples_analysed>
  <average_quality_score>{avg:.1f}/100</average_quality_score>
  <recurring_problems>
{issue_summary}
  </recurring_problems>
</failure_data>

<current_prompt_excerpt>
{current_prompt_excerpt[:1500]}
</current_prompt_excerpt>

Think step by step:
1. What failure mode do these problems point to?
2. Which specific part of the prompt causes it?
3. What minimal change would fix it without breaking other behaviour?

Respond in this structure:
<refinement>
  <root_cause>Specific diagnosis</root_cause>
  <failure_mode>false_positives|false_negatives|wrong_format|wrong_severity|hallucination</failure_mode>
  <prompt_fix>The specific text to add or replace in the prompt</prompt_fix>
  <expected_improvement>What metric should improve by how much</expected_improvement>
</refinement>"""

        try:
            config = self.router.get_config(TaskType.PROMPT_OPTIMIZE)
            resp = self.client.messages.create(
                **config.request_kwargs(),
                messages=[{"role": "user", "content": refinement_prompt}]
            )
            # The first block may be a thinking block — join the text blocks only.
            raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")

            def extract(tag):
                m = re.search(rf"<{tag}>(.*?)</{tag}>", raw, re.DOTALL)
                return m.group(1).strip() if m else ""

            result = {
                "agent_type": agent_type,
                "samples_analysed": len(recent),
                "avg_failure_score": round(avg, 1),
                "root_cause": extract("root_cause"),
                "failure_mode": extract("failure_mode"),
                "prompt_fix": extract("prompt_fix"),
                "expected_improvement": extract("expected_improvement"),
            }
            self._refinement_history.append(result)
            return result

        except Exception as e:
            return {"error": str(e)}

    def full_report(self) -> dict:
        """Aggregate optimization statistics."""
        if not self._feedback_log:
            return {"message": "No feedback recorded yet."}

        by_agent: dict[str, list[float]] = {}
        total_fp = 0
        total_fn = 0
        for fb in self._feedback_log:
            by_agent.setdefault(fb.agent_type, []).append(fb.quality_score)
            total_fp += fb.false_positives
            total_fn += fb.false_negatives

        return {
            "total_reviews_tracked": len(self._feedback_log),
            "total_false_positives": total_fp,
            "total_false_negatives": total_fn,
            "by_agent": {
                agent: {
                    "avg_score": round(sum(scores) / len(scores), 1),
                    "count": len(scores),
                }
                for agent, scores in by_agent.items()
            },
            "active_ab_tests": {
                agent: self.ab_status(agent)
                for agent in self._ab_tests
            },
            "refinements_suggested": len(self._refinement_history),
        }
