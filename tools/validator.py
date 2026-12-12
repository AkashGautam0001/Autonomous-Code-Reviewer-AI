"""
tools/validator.py
━━━━━━━━━━━━━━━━━
Tool input validation — the security layer between the LLM and your filesystem.

CONCEPT APPLIED: Tool call security — validating inputs before execution.
Also: Prompt injection defense — blocks path traversal, shell injection,
and malicious patterns the LLM might be tricked into generating.
"""

import os
import re
from typing import Any


class ValidationError(Exception):
    pass


# Patterns that are NEVER allowed in path-like tool inputs.
# They are deliberately NOT applied to free-text fields (review content, search
# patterns): markdown uses backticks, and a security finding may legitimately
# quote an injection payload it discovered. No tool ever invokes a shell, and
# path containment is enforced separately by ToolExecutor._safe_path.
PATH_FIELDS = ("file_path", "directory_path", "directory", "path")

BLOCKED_PATTERNS = [
    r"\.\./",  # path traversal
    r"\.\.\\",  # windows path traversal
    r"~\/",  # home directory escape
    r"\/etc\/",  # system dirs
    r"\/proc\/",
    r"\/sys\/",
    r"\/dev\/",
    r"\$\(",  # shell command substitution
    r"`",  # backtick shell execution
    r"\|\s*rm",  # pipe to rm
    r";\s*rm",  # semicolon then rm
    r"&&\s*rm",  # rm chaining
    r"ignore.{0,20}previous.{0,20}instructions",  # prompt injection in file paths
    r"you are now",  # persona injection
]

_COMPILED_BLOCKS = [re.compile(p, re.IGNORECASE) for p in BLOCKED_PATTERNS]

# Allowed file extensions for read operations
ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".go",
    ".rs",
    ".cpp",
    ".c",
    ".h",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".sh",
    ".bash",
    ".zsh",
    ".sql",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".json",
    ".xml",
    ".md",
    ".txt",
    ".env.example",
    ".html",
    ".css",
    ".scss",
    ".less",
    ".dockerfile",
    ".makefile",
    ".gitignore",
    ".lock",  # package-lock.json, Cargo.lock etc
}

MAX_FILE_SIZE_BYTES = 500_000  # 500KB
MAX_SEARCH_PATTERN_LENGTH = 200
MAX_PATH_LENGTH = 500


class ToolInputValidator:
    """Validates all LLM-generated tool inputs before they touch the filesystem."""

    def __init__(self, project_root: str):
        self.project_root = project_root

    def validate(self, tool_name: str, inputs: dict[str, Any]):
        """
        Run all validation checks for a tool call.
        Raises ValidationError with a descriptive message if anything is wrong.
        """
        if not isinstance(inputs, dict):
            raise ValidationError("Tool input must be a JSON object")

        # Path fields: block traversal / shell / injection patterns
        for key, val in inputs.items():
            if key in PATH_FIELDS:
                if not isinstance(val, str):
                    raise ValidationError(f"Field '{key}' must be a string")
                if "\x00" in val:
                    raise ValidationError(f"Field '{key}' contains a NUL byte")
                self._check_injection_patterns(val, key)
                self._check_length(val, key)

        # Tool-specific validation
        validators = {
            "read_file": self._validate_read_file,
            "list_directory": self._validate_list_directory,
            "search_in_files": self._validate_search,
            "get_git_log": self._validate_git_log,
            "analyse_imports": self._validate_read_file,  # same rules
            "write_review_section": self._validate_write_section,
        }

        validator = validators.get(tool_name)
        if validator:
            validator(inputs)

    def _check_injection_patterns(self, value: str, field: str):
        for pattern in _COMPILED_BLOCKS:
            if pattern.search(value):
                raise ValidationError(
                    f"Field '{field}' contains a blocked pattern — possible injection attempt"
                )

    def _check_length(self, value: str, field: str):
        if len(value) > MAX_PATH_LENGTH and field in PATH_FIELDS:
            raise ValidationError(
                f"Field '{field}' exceeds max length ({MAX_PATH_LENGTH})"
            )

    def _validate_read_file(self, inputs: dict):
        path = inputs.get("file_path", "")
        if not path:
            raise ValidationError("file_path is required and cannot be empty")

        # Check extension is allowed
        _, ext = os.path.splitext(path.lower())
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise ValidationError(
                f"File extension '{ext}' is not in the allowed list for code review. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

        # Check line range is sane
        start = inputs.get("start_line")
        end = inputs.get("end_line")
        if start is not None and (isinstance(start, bool) or not isinstance(start, int) or start < 1):
            raise ValidationError("start_line must be a positive integer")
        if end is not None and (isinstance(end, bool) or not isinstance(end, int) or end < 1):
            raise ValidationError("end_line must be a positive integer")
        if start and end and start > end:
            raise ValidationError(
                f"start_line ({start}) cannot be greater than end_line ({end})"
            )

        # Check actual file size if it exists (absolute paths are resolved as-is)
        full_path = path if os.path.isabs(path) else os.path.join(self.project_root, path)
        if (
            os.path.exists(full_path)
            and os.path.getsize(full_path) > MAX_FILE_SIZE_BYTES
        ):
            raise ValidationError(
                f"File is too large for direct reading ({os.path.getsize(full_path):,} bytes). "
                f"Use start_line/end_line to read specific sections."
            )

    def _validate_list_directory(self, inputs: dict):
        path = inputs.get("directory_path", "")
        if not path:
            raise ValidationError("directory_path is required")

        # Validate extensions list if provided
        exts = inputs.get("extensions", [])
        if exts:
            if not isinstance(exts, list):
                raise ValidationError("extensions must be a list of strings")
            for ext in exts:
                if not isinstance(ext, str) or not ext.startswith("."):
                    raise ValidationError(
                        f"Invalid extension format: '{ext}' — must start with '.'"
                    )

    def _validate_search(self, inputs: dict):
        pattern = inputs.get("pattern", "")
        if not isinstance(pattern, str) or not pattern:
            raise ValidationError("pattern is required")
        if len(pattern) > MAX_SEARCH_PATTERN_LENGTH:
            raise ValidationError(
                f"Search pattern too long (max {MAX_SEARCH_PATTERN_LENGTH} chars)"
            )

        max_r = inputs.get("max_results", 20)
        if not isinstance(max_r, int) or max_r < 1 or max_r > 200:
            raise ValidationError("max_results must be between 1 and 200")

    def _validate_git_log(self, inputs: dict):
        path = inputs.get("path", "")
        if not path:
            raise ValidationError("path is required")
        mc = inputs.get("max_commits", 10)
        if not isinstance(mc, int) or mc < 1 or mc > 100:
            raise ValidationError("max_commits must be between 1 and 100")

    def _validate_write_section(self, inputs: dict):
        content = inputs.get("content", "")
        if not isinstance(content, str):
            raise ValidationError("Review section content must be a string")
        if len(content) > 50_000:
            raise ValidationError("Review section content too long (max 50,000 chars)")
        if not content.strip():
            raise ValidationError("Review section content cannot be empty")
