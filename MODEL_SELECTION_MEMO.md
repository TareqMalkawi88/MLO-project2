# Model Selection Memo — AI381 Project Part 2

- Role: Person 1 — LLM Setup & Model Selection
- Runtime: Ollama 0.40.25 (http://127.0.0.1:11434) on WSL2 Ubuntu
- Selected Primary Model: qwen2.5:3b (1.9 GB)
- Comparison Model: llama3.2:3b (2.0 GB)

## Benchmark Summary
- qwen2.5:3b: ~1.36s warm wall time, ~75.56 tok/s, coherent Arabic output
- llama3.2:3b: ~29.31s cold wall time, ~74.12 tok/s, mixed script artifact in Arabic test

## Criteria
- Quality & Arabic Ability: qwen2.5:3b preferred for cleaner Arabic responses.
- Latency: Comparable warm throughput (~74–76 tok/s).
- Cost: $0 local API spend during evaluation.
- License: Verify exact upstream model-card license terms in repo docs.
- Data Residency: 100% local execution; no external prompt egress.
