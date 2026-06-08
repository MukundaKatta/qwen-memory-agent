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
python -m unittest discover -s tests     # standard-library tests, no deps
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

## API reference

Everything is importable from the top-level `qwen_memory` package.

| Symbol | Kind | Purpose |
| --- | --- | --- |
| `MemoryAgent(client, memory, executor=None, k=3, clock=time.time)` | class | The loop: `handle(task, tags=()) -> MemoryAnswer` recalls, proposes, acts, and records one `Experience`. |
| `ExperienceMemory(path=None, scorer=...)` | class | Persistent JSONL store. `add`, `recall(task, k=3, tags=None, min_score=0.0)`, `consolidate()`, `stats()`, `all()`, `len()`. Pass `path=None` for an in-memory store. |
| `Experience(task, approach, outcome, tags=[], note="", ts=0.0, id="")` | dataclass | One unit of memory; auto-derives a stable `id`. `to_dict()` / `from_dict()` for JSONL round-trips. |
| `Recall(experience, score)` | dataclass | A recalled experience with its similarity score. |
| `MemoryAnswer(task, approach, outcome, used_memory=[], note="")` | dataclass | What `handle` returns; `to_dict()` serializes the outcome enum to its string value. |
| `Outcome` | enum | `SUCCESS`, `FAILURE`, `PARTIAL`, `UNKNOWN`. |
| `QwenClient(model="qwen-plus", api_key=None, base_url=...)` | class | Live Qwen Cloud client (needs the `openai` SDK + `DASHSCOPE_API_KEY`). |
| `FakeQwenClient(responder=None)` | class | Offline, deterministic, memory-aware client for demos and tests. |
| `similarity(task_a, task_b, tags_a=(), tags_b=())` | func | Dependency-free recall scorer (Jaccard token overlap + tag bonus). Also exposes `jaccard` and `tokens`. |

### Swapping in a custom recall scorer

`recall` ranking is a single injectable callable `(task: str, exp: Experience) -> float`,
so you can replace the built-in token scorer with embeddings or a vector DB without
touching the agent:

```python
def embedding_scorer(task: str, exp: Experience) -> float:
    return cosine(embed(task), embed(exp.task))   # your model

memory = ExperienceMemory(path="experience.jsonl", scorer=embedding_scorer)
```

## Testing

The core, the offline demo, and the whole test suite are pure standard library, so
nothing needs to be installed:

```bash
python -m unittest discover -s tests      # run the suite
python -m unittest discover -s tests -v   # verbose
```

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
tests/                     # standard-library unittest suite (memory + agent + similarity), zero deps
docs/                      # architecture + Alibaba Cloud deploy guide
server.py                  # FastAPI backend (shared persistent memory)
```

## License

MIT. See [LICENSE](LICENSE).
