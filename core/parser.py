"""
core/parser.py
━━━━━━━━━━━━━
XML output parser for all agent types.

CONCEPT APPLIED: XML tags for output structure — Claude's superpower.
Reliable extraction of structured findings from LLM output.
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class Finding:
    agent_type: str
    severity: str
    content: str
    line: Optional[int] = None
    bug_type: Optional[str] = None
    cwe: Optional[str] = None
    priority: Optional[str] = None

    @property
    def severity_rank(self) -> int:
        return {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}.get(self.severity, 5)

    def to_markdown(self) -> str:
        icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢", "info": "ℹ️"}.get(self.severity, "•")
        header = f"{icon} **{self.severity.upper()}**"
        if self.line:
            header += f" — Line {self.line}"
        if self.bug_type:
            header += f" `{self.bug_type}`"
        if self.cwe:
            header += f" ({self.cwe})"
        return f"{header}\n\n{self.content.strip()}"


def _extract_tag(text: str, tag: str, default: str = "") -> str:
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else default


def _extract_attr(tag_text: str, attr: str) -> Optional[str]:
    m = re.search(rf'{attr}=["\']([^"\']+)["\']', tag_text, re.IGNORECASE)
    return m.group(1) if m else None


class ReviewParser:
    """Parses structured XML output from review agents into Finding objects."""

    def parse_findings(self, raw_text: str, agent_type: str) -> list[Finding]:
        """Route to the correct parser based on agent type."""
        parsers = {
            "bug_hunter": self._parse_bugs,
            "security_auditor": self._parse_security,
            "refactor_advisor": self._parse_refactors,
            "test_writer": self._parse_tests,
            "architect": self._parse_architecture,
        }
        parser = parsers.get(agent_type, self._parse_bugs)
        findings = parser(raw_text)

        # Sort by severity
        return sorted(findings, key=lambda f: f.severity_rank)

    def _parse_bugs(self, text: str) -> list[Finding]:
        findings = []
        # Find the findings block
        findings_block = _extract_tag(text, "findings", text)

        # Check for "none" tag
        if _extract_tag(findings_block, "none"):
            return []

        # Extract all <bug> tags
        bug_pattern = re.compile(r"<bug([^>]*)>(.*?)</bug>", re.DOTALL | re.IGNORECASE)
        for match in bug_pattern.finditer(findings_block):
            attrs = match.group(1)
            content = match.group(2).strip()

            severity = _extract_attr(attrs, "severity") or "medium"
            line_str = _extract_attr(attrs, "line")
            line = int(line_str) if line_str and line_str.isdigit() else None
            bug_type = _extract_attr(attrs, "type")

            findings.append(Finding(
                agent_type="bug_hunter",
                severity=severity,
                content=content,
                line=line,
                bug_type=bug_type,
            ))
        return findings

    def _parse_security(self, text: str) -> list[Finding]:
        findings = []
        block = _extract_tag(text, "security_findings", text)
        pattern = re.compile(r"<finding([^>]*)>(.*?)</finding>", re.DOTALL | re.IGNORECASE)

        for match in pattern.finditer(block):
            attrs = match.group(1)
            content = match.group(2).strip()
            severity = _extract_attr(attrs, "severity") or "medium"
            cwe = _extract_attr(attrs, "cwe")
            line_str = _extract_attr(attrs, "line")
            line = int(line_str) if line_str and line_str.isdigit() else None

            findings.append(Finding(
                agent_type="security_auditor",
                severity=severity,
                content=content,
                line=line,
                cwe=cwe,
            ))
        return findings

    def _parse_refactors(self, text: str) -> list[Finding]:
        findings = []
        block = _extract_tag(text, "refactor_suggestions", text)
        pattern = re.compile(r"<suggestion([^>]*)>(.*?)</suggestion>", re.DOTALL | re.IGNORECASE)

        for match in pattern.finditer(block):
            attrs = match.group(1)
            content = match.group(2).strip()
            priority = _extract_attr(attrs, "priority") or "medium"
            # Map priority to severity for unified display
            sev_map = {"high": "high", "medium": "medium", "low": "low"}
            severity = sev_map.get(priority, "medium")

            problem = _extract_tag(content, "problem")
            benefit = _extract_tag(content, "benefit")
            before = _extract_tag(content, "before")
            after = _extract_tag(content, "after")

            formatted = f"**Problem:** {problem}\n**Benefit:** {benefit}"
            if before:
                formatted += f"\n\n```\n# Before\n{before}\n```"
            if after:
                formatted += f"\n\n```\n# After\n{after}\n```"

            findings.append(Finding(
                agent_type="refactor_advisor",
                severity=severity,
                content=formatted,
                priority=priority,
            ))
        return findings

    def _parse_tests(self, text: str) -> list[Finding]:
        block = _extract_tag(text, "test_suite", text)
        tests_content = _extract_tag(block, "tests", block)
        coverage = _extract_tag(block, "coverage_notes", "")

        if not tests_content.strip():
            return []

        content = f"```python\n{tests_content.strip()}\n```"
        if coverage:
            content += f"\n\n**Coverage notes:** {coverage}"

        return [Finding(
            agent_type="test_writer",
            severity="info",
            content=content,
        )]

    def _parse_architecture(self, text: str) -> list[Finding]:
        findings = []
        block = _extract_tag(text, "architecture_analysis", text)

        overview = _extract_tag(block, "overview")
        if overview:
            findings.append(Finding(
                agent_type="architect",
                severity="info",
                content=f"**Overview:** {overview}",
            ))

        pattern = re.compile(r"<concern([^>]*)>(.*?)</concern>", re.DOTALL | re.IGNORECASE)
        for match in pattern.finditer(block):
            attrs = match.group(1)
            content = match.group(2).strip()
            severity = _extract_attr(attrs, "severity") or "medium"
            findings.append(Finding(
                agent_type="architect",
                severity=severity,
                content=content,
            ))
        return findings

    def build_markdown_report(
        self,
        results: list[dict],
        project_path: str,
    ) -> str:
        """Build a full markdown report from all agent results."""
        lines = [
            f"# DevMind AI Code Review Report",
            f"\nProject: `{project_path}`\n",
            "---\n",
        ]

        all_findings: list[Finding] = []
        for result in results:
            all_findings.extend(result.get("findings", []))

        if not all_findings:
            lines.append("✅ No issues found across all reviewed files.\n")
            return "\n".join(lines)

        # Summary counts
        by_severity = {}
        for f in all_findings:
            by_severity[f.severity] = by_severity.get(f.severity, 0) + 1

        lines.append("## Summary\n")
        for sev in ["critical", "high", "medium", "low", "info"]:
            count = by_severity.get(sev, 0)
            if count:
                icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢", "info": "ℹ️"}[sev]
                lines.append(f"- {icon} **{sev.capitalize()}**: {count}")

        lines.append("")

        # Group by agent type
        by_agent: dict[str, list[Finding]] = {}
        for f in all_findings:
            by_agent.setdefault(f.agent_type, []).append(f)

        section_names = {
            "bug_hunter": "🐛 Bugs",
            "security_auditor": "🔐 Security",
            "refactor_advisor": "♻️ Refactoring",
            "test_writer": "🧪 Generated Tests",
            "architect": "🏗️ Architecture",
        }

        for agent, findings in by_agent.items():
            section = section_names.get(agent, agent)
            lines.append(f"\n## {section}\n")
            for finding in sorted(findings, key=lambda f: f.severity_rank):
                lines.append(finding.to_markdown())
                lines.append("")

        # Stats
        lines.append("\n---")
        lines.append("## Review Statistics\n")
        for result in results:
            lines.append(
                f"- `{result.get('target', 'unknown')}` — "
                f"{result.get('tool_calls_made', 0)} tool calls, "
                f"{result.get('iterations', 0)} iterations, "
                f"model: `{result.get('model_used', 'unknown')}`"
            )

        return "\n".join(lines)
