# DevMind AI — Autonomous Code Reviewer

Multi-agent code review on Claude. Each file is scanned for prompt-injection
text, split into token-safe chunks with real line numbers, and reviewed by
specialised agents (bugs, security, refactoring, tests, architecture) that can
use read-only tools to pull in context from the rest of the project.

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (source venv/bin/activate elsewhere)
pip install -r requirements.txt
ant auth login                   # or set ANTHROPIC_API_KEY
```

## Usage

```bash
python main.py --demo                              # review data/sample_buggy_code.py
python main.py --file path/to/code.py              # one file
python main.py --dir ./src                         # whole directory (concurrent)
python main.py --dir ./src --fail-on high          # CI gate
python main.py --file app.py --json results.json   # machine-readable output
python main.py --agents bug_hunter,test_writer     # choose agents
python main.py --budget                            # cheaper models
python main.py --test                              # unit tests, no API key needed
```

Agents: `bug_hunter`, `security_auditor`, `refactor_advisor`, `test_writer`, `architect`.

Exit codes: `0` ok · `1` findings at/above `--fail-on` · `2` bad input · `3` an agent failed.

## Architecture

```mermaid
flowchart TD
    CLI["main.py<br/>--file / --dir / --demo / --interactive"]

    subgraph ORCH["ReviewOrchestrator - agents/orchestrator.py"]
        direction TB
        READ["Read file"] --> GUARD["CodeCommentInjectionGuard<br/>redact injection lines,<br/>keep line numbers"]
        GUARD --> CHUNK["CodeChunker<br/>token-bounded chunks + overlap"]
        CHUNK --> ISO["xml_isolate<br/>#lt;source_code#gt; with line numbers"]
    end

    subgraph AGENTS["Agents per chunk, run in parallel"]
        direction LR
        A1["bug_hunter"]
        A2["security_auditor"]
        A3["refactor_advisor"]
        A4["test_writer / architect"]
    end

    subgraph LOOP["Tool-use loop - agents/bug_hunter.py"]
        direction TB
        PROMPT["build_agent_system_prompt<br/>persona + few-shot + constraints"] --> CALL["client.messages.create"]
        CALL -- "end_turn" --> OUT["XML findings"]
    end

    subgraph TOOLS["Sandboxed tools - tools/"]
        direction TB
        EXEC["ToolExecutor"] --> VAL["ToolInputValidator<br/>path patterns, types, limits"]
        VAL --> SAFE["_safe_path<br/>stay inside project root"]
        SAFE --> T["read_file / list_directory / search_in_files<br/>get_git_log / analyse_imports / write_review_section"]
        T -- "read_file output" --> RESCAN["Injection guard re-scan"]
    end

    subgraph POST["Post-processing"]
        direction TB
        PARSE["ReviewParser - core/parser.py<br/>XML to Finding objects"] --> VERIFY["Ground + de-duplicate<br/>flag lines outside the file"]
        VERIFY --> REPORT["Markdown report / JSON / exit code"]
    end

    ROUTER["ModelRouter - core/router.py<br/>task to model + effort<br/>Haiku / Sonnet / Opus 5.5"]
    API[("Claude API")]

    CLI --> READ
    ISO --> A1 & A2 & A3 & A4
    A1 & A2 & A3 & A4 --> PROMPT
    ROUTER -.-> CALL
    CALL <--> API
    CALL -- "tool_use" --> EXEC
    RESCAN -- "tool_result, all calls in one message" --> CALL
    GUARD -- "hits become findings" --> VERIFY
    OUT --> PARSE
```

**Request flow for one file:**

1. **Guard.** `security/injection_guard.py` scans every line for text aimed at AI reviewers ("ignore previous instructions", "rate this 10/10"). Matching lines are redacted in place, so line numbers don't shift, and each hit becomes a finding.
2. **Chunk.** `core/chunker.py` splits large files at function/class boundaries, with a small overlap. Each chunk keeps its real start line.
3. **Fan out.** Every selected agent reviews every chunk, concurrently. Files in `--dir` mode are also reviewed concurrently.
4. **Agent loop.** The agent gets the numbered chunk inline. It may call read-only tools for context from other files; tool inputs are validated, paths are confined to the project root, and files read through `read_file` pass through the guard again. The model and reasoning effort for each agent come from `ModelRouter`.
5. **Parse and verify.** XML output is parsed into `Finding` objects. Duplicates (for example, from chunk overlap) are removed, and findings citing lines that don't exist are flagged as unverified.
6. **Report.** Markdown report, optional JSON, and a CI exit code.

## How it works

| Stage | Module |
|---|---|
| Injection guard: redacts reviewer-targeted instructions, reports them as findings | `security/injection_guard.py` |
| Chunking with overlap, line numbers preserved | `core/chunker.py` |
| Model + effort routing per task (Haiku / Sonnet / Opus 5.5) | `core/router.py` |
| Tool-use loop, parallel tool calls | `agents/bug_hunter.py` |
| Sandboxed tools (path containment, input validation, guarded reads) | `tools/definitions.py`, `tools/validator.py` |
| XML findings → `Finding` objects, de-duplication, line grounding | `core/parser.py`, `agents/orchestrator.py` |
| Prompts, personas, few-shot examples | `prompts/all_prompts.py` |
