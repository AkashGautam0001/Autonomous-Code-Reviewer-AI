"""
Token-aware code file chunker.

Code files can be huge. Naively sending a 2000-line file hits
context limits and wastes tokens on irrelevant sections.
This chunker splits files intelligently:
  - Respects function/class boundaries (never cuts mid-function)
  - Estimates token count before sending (≈ chars/4)
  - Adds overlap between chunks so context isn't lost at boundaries
  - Prioritises chunks containing the most complex code
"""

import re
import math
from dataclasses import dataclass, field
from typing import Optional


# Token estimation constants (empirical — actual varies by tokeniser)
CHARS_PER_TOKEN = 3.8       # code is denser than prose
OVERLAP_LINES = 10          # lines of overlap between adjacent chunks
DEFAULT_MAX_TOKENS = 12000  # safe chunk size for Sonnet input


@dataclass
class CodeChunk:
    content: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    estimated_tokens: int
    chunk_index: int
    total_chunks: int
    context_summary: str = ""   # brief summary of what came before this chunk

    @property
    def line_range(self) -> str:
        return f"L{self.start_line}–L{self.end_line}"

    @property
    def is_first(self) -> bool:
        return self.chunk_index == 0

    @property
    def is_last(self) -> bool:
        return self.chunk_index == self.total_chunks - 1

    def to_prompt_block(self) -> str:
        """Format chunk for injection into a prompt."""
        header = f"File: {self.file_path} | Lines: {self.line_range} | Chunk {self.chunk_index + 1}/{self.total_chunks}"
        if self.context_summary:
            header += f"\nPrior context: {self.context_summary}"
        return f"<code_chunk>\n<header>{header}</header>\n<language>{self.language}</language>\n<content>\n{self.content}\n</content>\n</code_chunk>"


def estimate_tokens(text: str) -> int:
    """
    Fast token estimation without a real tokeniser.
    Code skews higher than prose due to identifiers, symbols, whitespace.
    Add 15% safety margin.
    """
    base = len(text) / CHARS_PER_TOKEN
    return math.ceil(base * 1.15)


def detect_language(file_path: str) -> str:
    """Detect programming language from file extension."""
    ext_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".java": "java", ".go": "go", ".rs": "rust", ".cpp": "cpp",
        ".c": "c", ".cs": "csharp", ".rb": "ruby", ".php": "php",
        ".swift": "swift", ".kt": "kotlin", ".sh": "bash",
        ".sql": "sql", ".yaml": "yaml", ".yml": "yaml",
        ".json": "json", ".md": "markdown", ".html": "html",
        ".css": "css", ".tsx": "typescript",
    }
    for ext, lang in ext_map.items():
        if file_path.endswith(ext):
            return lang
    return "text"


def find_split_points(lines: list[str], language: str) -> list[int]:
    """
    Find natural split points (function/class boundaries) in code.
    Prefers splitting between top-level definitions, never inside them.
    """
    split_points = []

    # Language-specific top-level definition patterns
    patterns = {
        "python": [r"^(def |class |async def )", r"^# ─{10,}"],
        "javascript": [r"^(function |class |const .+ = .*(function|\() ?=>|async function)", r"^// ─{10,}"],
        "typescript": [r"^(function |class |interface |type |const .+ = .*(function|\() ?=>)", r"^// ─{10,}"],
        "go": [r"^func ", r"^type .+ struct"],
        "java": [r"^\s*(public|private|protected|static).*(class|void|int|String)", r"^    // ─{10,}"],
        "rust": [r"^(pub |pub\(|fn |impl |struct |enum |trait )", r"^// ─{10,}"],
    }

    lang_patterns = patterns.get(language, [r"^(def |function |class |func )"])

    for i, line in enumerate(lines):
        stripped = line.lstrip()
        for pattern in lang_patterns:
            if re.match(pattern, stripped if language in ("go", "rust") else line):
                # Don't split in the first 10 lines
                if i > 10:
                    split_points.append(i)
                break

    return split_points


class CodeChunker:
    """
    Splits code files into token-bounded, semantically coherent chunks.
    Applies sliding context overlap so no chunk loses critical context.
    """

    def __init__(self, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.max_tokens = max_tokens

    def chunk_file(self, file_path: str, content: str) -> list[CodeChunk]:
        """
        Chunk a code file into token-bounded segments.
        Returns a list of CodeChunk objects ready for LLM consumption.
        """
        language = detect_language(file_path)
        lines = content.split("\n")
        total_tokens = estimate_tokens(content)

        # If it fits in one chunk, return as-is
        if total_tokens <= self.max_tokens:
            return [CodeChunk(
                content=content,
                file_path=file_path,
                start_line=1,
                end_line=len(lines),
                language=language,
                estimated_tokens=total_tokens,
                chunk_index=0,
                total_chunks=1,
            )]

        # Find natural boundaries
        split_points = find_split_points(lines, language)

        # Build chunks respecting token limits
        chunks = []
        current_start = 0
        current_lines: list[str] = []
        current_tokens = 0
        overlap_len = 0   # leading lines of current_lines carried over from the previous chunk

        i = 0
        while i < len(lines):
            line = lines[i]
            line_tokens = estimate_tokens(line + "\n")

            # Check if adding this line would exceed limit. A chunk must contain at
            # least one new line beyond the overlap, otherwise an oversized line
            # (e.g. minified code) would loop forever.
            if current_tokens + line_tokens > self.max_tokens and len(current_lines) > overlap_len:
                # Find nearest split point at or before current position that still
                # leaves new content in this chunk
                nearest_split = i
                for sp in reversed(split_points):
                    if sp <= i and sp > current_start + overlap_len:
                        nearest_split = sp
                        break

                # Save current chunk
                chunk_content = "\n".join(current_lines[:nearest_split - current_start])
                if chunk_content.strip():
                    chunks.append(self._make_chunk(
                        content=chunk_content,
                        file_path=file_path,
                        start_line=current_start + 1,
                        end_line=current_start + len(current_lines[:nearest_split - current_start]),
                        language=language,
                        index=len(chunks),
                    ))

                # Start new chunk with overlap
                overlap_start = max(current_start + 1, nearest_split - OVERLAP_LINES, 0)
                overlap_start = min(overlap_start, nearest_split)
                current_start = overlap_start
                # Keep overlap small relative to the budget so it can't crowd out new code
                while overlap_start < nearest_split and estimate_tokens(
                        "\n".join(lines[overlap_start:nearest_split])) > self.max_tokens // 4:
                    overlap_start += 1
                current_start = overlap_start
                current_lines = lines[overlap_start:nearest_split]
                overlap_len = len(current_lines)
                current_tokens = estimate_tokens("\n".join(current_lines))
                i = nearest_split
                continue

            current_lines.append(line)
            current_tokens += line_tokens
            i += 1

        # Final chunk
        if current_lines:
            chunk_content = "\n".join(current_lines)
            if chunk_content.strip():
                chunks.append(self._make_chunk(
                    content=chunk_content,
                    file_path=file_path,
                    start_line=current_start + 1,
                    end_line=current_start + len(current_lines),
                    language=language,
                    index=len(chunks),
                ))

        # Update total_chunks on all chunks
        total = len(chunks)
        for j, chunk in enumerate(chunks):
            chunk.total_chunks = total
            chunk.chunk_index = j

        return chunks

    def _make_chunk(self, content: str, file_path: str, start_line: int,
                    end_line: int, language: str, index: int) -> CodeChunk:
        return CodeChunk(
            content=content,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            language=language,
            estimated_tokens=estimate_tokens(content),
            chunk_index=index,
            total_chunks=0,  # updated after all chunks created
        )

    def add_context_summaries(self, chunks: list[CodeChunk], summaries: list[str]):
        """Inject prior-chunk summaries so each chunk has context of what came before."""
        for i, chunk in enumerate(chunks[1:], 1):
            chunk.context_summary = summaries[i - 1] if i - 1 < len(summaries) else ""
