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
