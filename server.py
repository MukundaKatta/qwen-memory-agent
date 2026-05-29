"""HTTP backend for qwen-memory-agent, deployable on Alibaba Cloud.

One persistent ExperienceMemory is shared across requests, so the agent's memory
accumulates over time. Point MEMORY_PATH at a mounted volume so it survives
restarts.

    pip install -r requirements-server.txt
    export DASHSCOPE_API_KEY=sk-...
    uvicorn server:app --host 0.0.0.0 --port 8080

POST /handle  {"task": "...", "tags": ["ops"], "k": 3}
  -> {"answer": {...}, "stats": {...}}
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from qwen_memory import ExperienceMemory, MemoryAgent, QwenClient

app = FastAPI(title="qwen-memory-agent", version="0.1.0")

MEMORY_PATH = os.environ.get("MEMORY_PATH", "experience.jsonl")
# Shared, persistent memory so experience accumulates across requests/restarts.
_memory = ExperienceMemory(path=MEMORY_PATH)


class HandleRequest(BaseModel):
    task: str
    tags: list[str] = []
    k: int = 3
    model: str = "qwen-plus"


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "ok": True,
        "qwen_key_set": bool(os.environ.get("DASHSCOPE_API_KEY")),
        "memory_count": len(_memory),
    }


@app.post("/handle")
def handle(req: HandleRequest) -> dict[str, Any]:
    agent = MemoryAgent(QwenClient(model=req.model), _memory, k=req.k)
    ans = agent.handle(req.task, tuple(req.tags))
    return {"answer": ans.to_dict(), "stats": _memory.stats()}


@app.get("/memory/stats")
def memory_stats() -> dict[str, Any]:
    return _memory.stats()


@app.post("/memory/consolidate")
def memory_consolidate() -> dict[str, Any]:
    removed = _memory.consolidate()
    return {"removed": removed, "stats": _memory.stats()}
