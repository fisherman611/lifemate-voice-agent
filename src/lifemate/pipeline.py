"""Speech -> transcript -> app retrieval -> agent -> tool calls, for one data split."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .agent import Agent, AgentResult
from .catalog import load_apps
from .config import PipelineConfig
from .llm import VLLMServer
from .retrieval import AppRetriever, load_encoder

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_split(root: str | Path) -> Path:
    """The split directory under `root`, or `root` itself when it is one."""
    root = Path(root).resolve()
    for directory in [*sorted(p for p in root.iterdir() if p.is_dir()), root]:
        if (directory / f"{directory.name}_tools_catalog.json").exists():
            return directory
    raise FileNotFoundError(f"no <split>/<split>_tools_catalog.json under {root}")


def load_samples(split_dir: Path) -> list[dict]:
    with open(split_dir / f"{split_dir.name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Prediction:
    sample_id: str
    transcript: str
    agent: AgentResult
    milliseconds: int


class Pipeline:
    """Holds the models for the lifetime of a `with` block."""

    def __init__(self, split_dir: Path, config: PipelineConfig):
        self.split_dir, self.config = split_dir, config
        self._server = VLLMServer(
            binary=config.vllm_bin,
            model_dir=config.models_dir / "llm",
            port=config.vllm_port,
            gpu_fraction=config.vllm_gpu_fraction,
            context_limit=config.agent.context_limit,
            log_path=Path(tempfile.gettempdir()) / "vllm.log",
        )

    def __enter__(self) -> Pipeline:
        started = time.perf_counter()
        self._server.start()  # first, because vLLM reserves a fixed share of the GPU
        try:
            self._load()
        except BaseException:
            self._server.stop()
            raise
        log.info("models ready in %.1fs", time.perf_counter() - started)
        return self

    def __exit__(self, *_: object) -> None:
        self._server.stop()

    def _load(self) -> None:
        from transformers import AutoTokenizer

        from .asr import SpeechRecognizer

        models, split = self.config.models_dir, self.split_dir
        sys.path.insert(0, str(split))  # each split ships its own zaic_tools
        from zaic_tools import ToolEnv

        self._tool_env = ToolEnv
        self._asr = SpeechRecognizer(models / "asr")
        apps = load_apps(split / f"{split.name}_tools_catalog.json")
        retriever = AppRetriever(apps, load_encoder(models / "retriever"), self.config.retrieval)
        tokenizer = AutoTokenizer.from_pretrained(models / "tokenizer")
        self._agent = Agent(apps, tokenizer, self._server.client, retriever, self.config.agent)

    def predict(self, sample: dict) -> Prediction:
        started = time.perf_counter()
        transcripts = self._asr.transcribe_sample(sample, self.split_dir)
        env = self._tool_env(self.split_dir.name, sample["id"], root=os.fspath(self.split_dir.parent))
        result = self._agent.run(sample, env, transcripts, elapsed=time.perf_counter() - started)
        milliseconds = round((time.perf_counter() - started) * 1000)
        return Prediction(sample["id"], transcripts[sample["id"]], result, milliseconds)
