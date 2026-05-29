# Architecture

qwen-memory-agent closes a loop between a Qwen model and a durable experience
store. The model reasons; the store remembers. Each pass makes the next one
smarter.

## The loop

```
                 ┌──────────────────────────────────────────┐
   new task ───▶ │ ExperienceMemory.recall(task, k, tags)    │
                 │  score every stored Experience by          │
                 │  Jaccard(token overlap) + tag bonus        │
                 └───────────────────┬──────────────────────┘
                                     │ top-k Recall(experience, score)
                                     ▼
                 ┌──────────────────────────────────────────┐
                 │ Qwen (Qwen Cloud, DashScope OpenAI API)   │
                 │  prompt includes recalled (task, approach, │
                 │  outcome) so it reuses wins, avoids fails  │
                 └───────────────────┬──────────────────────┘
                                     │ proposed approach
                                     ▼
                 ┌──────────────────────────────────────────┐
                 │ executor(task, approach) -> (Outcome,note) │
                 │  injected; wire to your real tools          │
                 └───────────────────┬──────────────────────┘
                                     │ outcome
                                     ▼
                 ┌──────────────────────────────────────────┐
                 │ ExperienceMemory.add(Experience)          │
                 │  append-only JSONL  ──▶  /data on disk     │
                 │  survives restarts; consolidate() dedups   │
                 └──────────────────────────────────────────┘
```

## Memory model

An `Experience` is the unit of memory: `(task, approach, outcome, tags, note, ts, id)`.
The store is an append-only JSONL file, which gives three properties for free:

1. **Durability** — restarting the process and re-opening the same path reloads
   every experience, so learning is not lost.
2. **Auditability** — one event per line; the whole learning history is greppable.
3. **Cheap accumulation** — `add` is an append; reads are linear scans, fine for
   the thousands-of-experiences scale a single agent produces.

`consolidate()` is the "accumulate signal, not noise" step: many identical
`(task, approach)` attempts collapse to the latest verdict, so a fix that was
flaky then fixed ends up represented by its current outcome.

## Recall

Default recall is dependency-free: lowercase token sets, stopword-filtered,
scored by Jaccard overlap, with a small bonus for shared tags. It is good enough
to retrieve the right past experience without shipping an embedding model. The
scorer is a single callable, so swapping in real embeddings (or a vector DB) is a
one-line change and the rest of the agent is unaffected.

## Why the model can't drift the memory

The model only ever proposes an approach; it never writes memory directly. The
agent records the structured `Experience` with the executor's real `Outcome`. So
the memory reflects what actually happened, not what the model claimed would
happen.
