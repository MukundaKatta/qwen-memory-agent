"""qwen-memory-agent: a Qwen Cloud agent with persistent, accumulating memory.

The agent recalls relevant past experiences for each new task, asks a Qwen model
to propose an approach that reuses what worked and avoids what failed, acts, and
records the new outcome. Memory persists to a JSONL file, so it survives restarts
and gets better at recurring problems over time.

Built for the Global AI Hackathon Series with Qwen Cloud (MemoryAgent track).
"""

from .types import Outcome, Experience, Recall, MemoryAnswer
from .memory import ExperienceMemory
from .similarity import similarity, jaccard, tokens
from .qwen_client import QwenClient, FakeQwenClient, memory_aware_responder
from .agent import MemoryAgent, default_executor

__version__ = "0.1.0"

__all__ = [
    "Outcome",
    "Experience",
    "Recall",
    "MemoryAnswer",
    "ExperienceMemory",
    "similarity",
    "jaccard",
    "tokens",
    "QwenClient",
    "FakeQwenClient",
    "memory_aware_responder",
    "MemoryAgent",
    "default_executor",
]
