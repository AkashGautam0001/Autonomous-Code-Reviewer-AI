devmind/
├── main.py                        ← CLI (demo / file / dir / interactive / test)
├── requirements.txt
│
├── core/
│   ├── chunker.py                 ← Token-aware file chunker (Tokenisation concept)
│   ├── router.py                  ← Haiku/Sonnet/Opus routing table (Model families)
│   ├── parser.py                  ← XML output extractor for all agents
│   └── optimizer.py               ← A/B testing + iterative refinement engine
│
├── agents/
│   ├── bug_hunter.py              ← Full tool-use loop + CoT + parallel calls
│   └── orchestrator.py            ← Parallel file scanning coordinator
│
├── tools/
│   ├── definitions.py             ← 6 tool schemas + safe implementations
│   └── validator.py               ← Input validation before every tool call
│
├── prompts/
│   └── all_prompts.py             ← Personas + few-shot + constraints + system prompts
│
├── security/
│   └── injection_guard.py         ← Code-comment injection scanner (unique to this domain)
│
├── memory/
│   └── context_manager.py         ← Sliding window + auto-summarisation
│
├── data/
│   └── sample_buggy_code.py       ← Intentional bugs + embedded injection attempt
│
└── tests/
    └── test_all.py                ← 92 unit tests across all components