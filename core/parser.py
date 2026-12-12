"""
core/parser.py
━━━━━━━━━━━━━
XML output parser for all agent types.

CONCEPT APPLIED: XML tags for output structure.
Reliable extraction of structured findings from LLM output, tolerant of the
small format drifts models make (attribute order, case, self-closing tags,
line ranges, synonym severities).
"""

import re
from dataclasses import dataclass, asdict
from typing import Optional


SEVERITY_ORDER = ["critical", "high", "medium", "low", "info"]
SEVERITY_ICONS = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢", "info": "ℹ️"}

_SEVERITY_ALIASES = {
    "crit": "critical", "blocker": "critical", "severe": "critical",
    "major": "high", "error": "high",
    "moderate": "medium", "med": "medium", "warning": "medium", "warn": "medium",
    "minor": "low", "trivial": "low",
    "informational": "info", "information": "info", "note": "info", "none": "info",
}


def normalize_severity(value: Optional[str], default: str = "medium") -> str:
    if not value:
        return default
    v = value.strip().lower()
    if v in SEVERITY_ORDER:
        return v
    return _SEVERITY_ALIASES.get(v, default)


def parse_line_range(value: Optional[str]) -> tuple[Optional[int], Optional[int]]:
    """Parse '12', 'L12', '12-15', '12–15', 'L12-L15', '12, 14' → (start, end)."""
    if not value:
        return None, None
    nums = [int(n) for n in re.findall(r"\d+", value)]
    if not nums:
        return None, None
    start, end = nums[0], (nums[1] if len(nums) > 1 else None)
    if end is not None and end < start:
        end = None
    return start, end


@dataclass
class Finding:
    agent_type: str
    severity: str
    content: str
    line: Optional[int] = None
    bug_type: Optional[str] = None
    cwe: Optional[str] = None
    priority: Optional[str] = None
    end_line: Optional[int] = None
    file_path: Optional[str] = None
    verified: Optional[bool] = None   # None = not checked; False = failed a grounding check

    def __post_init__(self):
        self.severity = normalize_severity(self.severity)

    @property
    def severity_rank(self) -> int:
        try:
            return SEVERITY_ORDER.index(self.severity)
        except ValueError:
            return len(SEVERITY_ORDER)

    @property
    def location(self) -> str:
        if self.line is None:
            return ""
        return f"L{self.line}" + (f"–L{self.end_line}" if self.end_line else "")

    def fingerprint(self) -> tuple:
        """Identity used to de-duplicate the same issue reported twice (e.g. in chunk overlap)."""
        kind = (self.bug_type or self.cwe or "").lower()
        if self.line is not None and kind:
            return (self.file_path, self.agent_type, self.line, kind)
        head = re.sub(r"\W+", " ", self.content.lower()).strip()[:80]
        return (self.file_path, self.agent_type, self.line, head)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        icon = SEVERITY_ICONS.get(self.severity, "•")
        header = f"{icon} **{self.severity.upper()}**"
        if self.line:
            header += f" — Line {self.line}" + (f"–{self.end_line}" if self.end_line else "")
        if self.bug_type:
            header += f" `{self.bug_type}`"
        if self.cwe:
            header += f" ({self.cwe})"
        if self.verified is False:
            header += " ⚠️ _unverified: line number outside reviewed code_"
        return f"{header}\n\n{self.content.strip()}"


def _tag_pattern(tag: str) -> re.Pattern:
    # (\s[^>]*)? so that <finding> does not also match <findings>
    return re.compile(rf"<{tag}(\s[^>]*)?>(.*?)</{tag}\s*>", re.DOTALL | re.IGNORECASE)


def _extract_tag(text: str, tag: str, default: str = "") -> str:
    """Return the inner text of the LAST <tag> block (the model's final answer)."""
    matches = list(_tag_pattern(tag).finditer(text))
    return matches[-1].group(2).strip() if matches else default


def _extract_attr(tag_text: str, attr: str) -> Optional[str]:
    m = re.search(rf'\b{attr}\s*=\s*(["\'])(.*?)\1', tag_text, re.IGNORECASE | re.DOTALL)
    return m.group(2).strip() if m and m.group(2).strip() else None


def _has_none_marker(block: str) -> bool:
    return re.search(r"<none\s*/?>", block, re.IGNORECASE) is not None


class ReviewParser:
    """Parses structured XML output from review agents into Finding objects."""

    def parse_findings(
        self, raw_text: str, agent_type: str, file_path: Optional[str] = None
    ) -> list[Finding]:
        """Route to the correct parser based on agent type."""
        parsers = {
            "bug_hunter": self._parse_bugs,
            "security_auditor": self._parse_security,
            "refactor_advisor": self._parse_refactors,
            "test_writer": self._parse_tests,
            "architect": self._parse_architecture,
        }
        parser = parsers.get(agent_type, self._parse_bugs)
        findings = parser(raw_text or "")
        for f in findings:
            f.file_path = file_path
        return sorted(findings, key=lambda f: f.severity_rank)

    def _parse_bugs(self, text: str) -> list[Finding]:
        block = _extract_tag(text, "findings", text)
        findings = []
        for match in _tag_pattern("bug").finditer(block):
            attrs, content = match.group(1) or "", match.group(2).strip()
            line, end = parse_line_range(_extract_attr(attrs, "line"))
            findings.append(Finding(
                agent_type="bug_hunter",
                severity=_extract_attr(attrs, "severity") or "medium",
                content=content,
                line=line,
                end_line=end,
                bug_type=_extract_attr(attrs, "type"),
            ))
        if not findings and _has_none_marker(block):
            return []
        return findings

    def _parse_security(self, text: str) -> list[Finding]:
        block = _extract_tag(text, "security_findings", text)
        findings = []
        # Accept both <finding> (the documented format) and <security_finding>
        for tag in ("finding", "security_finding"):
            for match in _tag_pattern(tag).finditer(block):
                attrs, content = match.group(1) or "", match.group(2).strip()
                line, end = parse_line_range(_extract_attr(attrs, "line"))
                findings.append(Finding(
                    agent_type="security_auditor",
                    severity=_extract_attr(attrs, "severity") or "medium",
                    content=content,
                    line=line,
                    end_line=end,
                    cwe=_extract_attr(attrs, "cwe"),
                    bug_type=_extract_attr(attrs, "type"),
                ))
        return findings

    def _parse_refactors(self, text: str) -> list[Finding]:
        block = _extract_tag(text, "refactor_suggestions", text)
        findings = []
        for match in _tag_pattern("suggestion").finditer(block):
            attrs, content = match.group(1) or "", match.group(2).strip()
            priority = normalize_severity(_extract_attr(attrs, "priority"), "medium")
            if priority not in ("high", "medium", "low"):
                priority = "medium"
            line, end = parse_line_range(_extract_attr(attrs, "line"))

            problem = _extract_tag(content, "problem")
            benefit = _extract_tag(content, "benefit")
            before = _extract_tag(content, "before")
            after = _extract_tag(content, "after")

            if problem or benefit:
                formatted = f"**Problem:** {problem}\n**Benefit:** {benefit}"
            else:
                formatted = content
            if before:
                formatted += f"\n\n**Before:**\n```\n{before}\n```"
            if after:
                formatted += f"\n\n**After:**\n```\n{after}\n```"

            findings.append(Finding(
                agent_type="refactor_advisor",
                severity=priority,
                content=formatted,
                priority=priority,
                line=line,
                end_line=end,
                bug_type=_extract_attr(attrs, "pattern"),
            ))
        return findings

    def _parse_tests(self, text: str) -> list[Finding]:
        block = _extract_tag(text, "test_suite", "")
        if not block:
            return []
        lang_match = re.search(r"<test_suite[^>]*\blanguage\s*=\s*[\"']([^\"']+)", text, re.IGNORECASE)
        language = lang_match.group(1) if lang_match else ""
        setup = _extract_tag(block, "setup")
        tests = _extract_tag(block, "tests")
        coverage = _extract_tag(block, "coverage_notes")
        code = "\n\n".join(part for part in (setup, tests) if part.strip())
        if not code.strip():
            return []
        content = f"```{language}\n{code.strip()}\n```"
        if coverage:
            content += f"\n\n**Coverage notes:** {coverage}"
        return [Finding(agent_type="test_writer", severity="info", content=content)]

    def _parse_architecture(self, text: str) -> list[Finding]:
        block = _extract_tag(text, "architecture_analysis", text)
        findings = []
        overview = _extract_tag(block, "overview")
        if overview:
            findings.append(Finding(agent_type="architect", severity="info",
                                    content=f"**Overview:** {overview}"))
        for match in _tag_pattern("concern").finditer(block):
            attrs, content = match.group(1) or "", match.group(2).strip()
            findings.append(Finding(
                agent_type="architect",
                severity=_extract_attr(attrs, "severity") or "medium",
                content=content,
            ))
        recs = _extract_tag(block, "recommendations")
        if recs:
            findings.append(Finding(agent_type="architect", severity="info",
                                    content=f"**Recommendations:** {recs}"))
        return findings

    def build_markdown_report(self, results: list[dict], project_path: str) -> str:
        """Build a full markdown report from all agent results."""
        lines = [
            "# DevMind AI Code Review Report",
            f"\nProject: `{project_path}`\n",
            "---\n",
        ]

        all_findings: list[Finding] = [f for r in results for f in r.get("findings", [])]
        errors = [r for r in results if r.get("error")]

        if errors:
            lines.append("## ⚠️ Agent Errors\n")
            lines.append("Some agents failed, so this report is incomplete:\n")
            for r in errors:
                lines.append(f"- `{r.get('agent_type')}` on `{r.get('target')}`: {r.get('error')}")
            lines.append("")

        if not all_findings:
            lines.append("✅ No issues found." if not errors else "No findings were produced.")
            lines.append("")
            return "\n".join(lines)

        by_severity: dict[str, int] = {}
        for f in all_findings:
            by_severity[f.severity] = by_severity.get(f.severity, 0) + 1

        lines.append("## Summary\n")
        for sev in SEVERITY_ORDER:
            if by_severity.get(sev):
                lines.append(f"- {SEVERITY_ICONS[sev]} **{sev.capitalize()}**: {by_severity[sev]}")
        lines.append("")

        section_names = {
            "guard": "🛡️ Prompt Injection Guard",
            "bug_hunter": "🐛 Bugs",
            "security_auditor": "🔐 Security",
            "refactor_advisor": "♻️ Refactoring",
            "test_writer": "🧪 Generated Tests",
            "architect": "🏗️ Architecture",
        }

        files = sorted({f.file_path or "" for f in all_findings})
        multi_file = len(files) > 1
        for file_path in files:
            file_findings = [f for f in all_findings if (f.file_path or "") == file_path]
            if multi_file:
                lines.append(f"\n# 📄 `{file_path}`\n")
            by_agent: dict[str, list[Finding]] = {}
            for f in file_findings:
                by_agent.setdefault(f.agent_type, []).append(f)
            for agent in sorted(by_agent, key=lambda a: list(section_names).index(a)
                                if a in section_names else len(section_names)):
                lines.append(f"\n## {section_names.get(agent, agent)}\n")
                for finding in sorted(by_agent[agent], key=lambda f: (f.severity_rank, f.line or 0)):
                    lines.append(finding.to_markdown())
                    lines.append("")

        lines.append("\n---")
        lines.append("## Review Statistics\n")
        for result in results:
            chunk = result.get("chunk")
            chunk_info = f" [{chunk}]" if chunk else ""
            lines.append(
                f"- `{result.get('agent_type', '?')}` on `{result.get('target', 'unknown')}`{chunk_info} — "
                f"{result.get('tool_calls_made', 0)} tool calls, "
                f"{result.get('iterations', 0)} iterations, "
                f"model: `{result.get('model_used', 'unknown')}`"
            )
        return "\n".join(lines)
