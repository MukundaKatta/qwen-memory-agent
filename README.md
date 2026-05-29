# qwen-memory-agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org)
[![Hackathon: Qwen Cloud](https://img.shields.io/badge/Hackathon-Qwen%20Cloud%20%C2%B7%20MemoryAgent-615ced.svg)](https://qwencloud-hackathon.devpost.com/)

A **Qwen Cloud** agent with a persistent, accumulating memory. For each task it
recalls the most relevant past experiences, asks a Qwen model to propose an
approach that reuses what worked and avoids what failed, acts, and records the
new outcome. Memory persists to disk, so the agent gets better at recurring
problems over time and **across restarts**.

Built for the **Global AI Hackathon Series with Qwen Cloud**, MemoryAgent track
(an agent with persistent memory that autonomously accumulates experience).

## Why this is different

A stateless agent solves the same problem from scratch every time, repeating
mistakes. This one treats every attempt as an `Experience` (task, approach,
outcome) and keeps them:

- **Recall** — token-overlap + tag similarity retrieves the closest past experiences for a new task (pluggable with a real embedding scorer).
- **Reuse / avoid** — the recalled outcomes go into the Qwen prompt, so a known-good fix gets reused and a known-bad one gets skipped.
- **Persistence** — memory is an append-only JSONL file; it survives process restarts and accumulates indefinitely.
- **Consolidation** — repeated `(task, approach)` pairs collapse to the latest verdict, so memory accumulates signal, not noise.

## Architecture

```
new task ──▶ ExperienceMemory.recall(task)  ──▶ top-k past experiences
                                                      │
                                                      ▼
                                        Qwen (Qwen Cloud, DashScope API)
                                        "reuse what worked, avoid what failed"
                                                      │  proposed approach
                                                      ▼
                                              execute (your tools)
                                                      │  outcome
                                                      ▼
                              ExperienceMemory.add(Experience)  ──▶  JSONL on disk
                              (persists across restarts; consolidate() dedups)
```

Details in [docs/architecture.md](docs/architecture.md).

## See it work with no credentials

```bash
python examples/offline_demo.py
```

The agent hits the same incident over time: cold attempt fails and is remembered,
the next attempt recalls that failure and succeeds, then after a simulated restart
it reloads memory from disk and reuses the known-good fix. An unrelated task
correctly gets no reuse.

```bash
python -m pytest -q     # 10 tests, no deps
```

## Use it from code

```python
from qwen_memory import MemoryAgent, ExperienceMemory, QwenClient

memory = ExperienceMemory(path="experience.jsonl")   # persists + accumulates
agent = MemoryAgent(QwenClient(model="qwen-plus"), memory)

answer = agent.handle("checkout service returns 500 errors", tags=("ops", "checkout"))
print(answer.approach, answer.outcome, answer.used_memory)
print(memory.stats())     # {'count': ..., 'success_rate': ..., 'top_tags': [...]}
```

`QwenClient` reads `DASHSCOPE_API_KEY` and calls Qwen models through the DashScope
OpenAI-compatible endpoint. Inject your own `executor=(task, approach) -> (Outcome, note)`
to wire real actions.

## Running on Qwen Cloud + Alibaba Cloud

`server.py` exposes the agent over HTTP with one shared persistent memory. Deploy
guide (with the `/data` volume so memory survives restarts) is in
[docs/alibaba-deploy.md](docs/alibaba-deploy.md); the helper is
`./deploy/alibaba.sh build|run|push`.

## Layout

```
qwen_memory/
  types.py        # Experience, Recall, MemoryAnswer, Outcome
  similarity.py   # dependency-free recall scorer (Jaccard + tag bonus)
  memory.py       # ExperienceMemory: persistent JSONL store, recall/consolidate/stats
  qwen_client.py  # live Qwen Cloud client + offline memory-aware fake
  agent.py        # MemoryAgent: recall -> propose -> act -> record
examples/offline_demo.py   # credential-free, shows memory accumulating across a restart
tests/                     # 10 tests (memory + agent), zero deps
docs/                      # architecture + Alibaba Cloud deploy guide
server.py                  # FastAPI backend (shared persistent memory)
```

## License

MIT. See [LICENSE](LICENSE).
