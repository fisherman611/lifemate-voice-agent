"""Runtime settings. Defaults reproduce the best public-leaderboard configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 8
    max_invalid_calls: int = 3
    max_repeated_calls: int = 3
    context_limit: int = 16_384  # competition limit: prompt + generation
    max_value_tokens: int = 200
    time_budget: float = 30.0  # seconds per sample, speech recognition included
    budget_margin: float = 2.0
    retry_empty_search: bool = True


@dataclass(frozen=True)
class RetrievalConfig:
    top_k_bm25: int = 4
    top_k_embedding: int = 5


@dataclass(frozen=True)
class PipelineConfig:
    models_dir: Path = Path("saved_models")
    vllm_bin: str = "vllm"
    vllm_port: int = 8000
    vllm_gpu_fraction: float = 0.6  # the rest of the GPU is left to the ASR model
    seed: int = 42
    agent: AgentConfig = field(default_factory=AgentConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    @classmethod
    def from_env(cls) -> PipelineConfig:
        env = os.environ
        return cls(
            models_dir=Path(env.get("MODELS_DIR", "saved_models")),
            vllm_bin=env.get("VLLM_BIN", "vllm"),
            vllm_port=int(env.get("VLLM_PORT", "8000")),
            vllm_gpu_fraction=float(env.get("GPU_UTIL", "0.6")),
            agent=AgentConfig(time_budget=float(env.get("TIME_BUDGET", "30"))),
        )
