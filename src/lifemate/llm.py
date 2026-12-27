"""vLLM client: single-token constrained choices and short completions, with a hard per-sample deadline."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .decisions import NO, YES, Kind, count_tokens, single_token_labels

_VALUE_STOPS = ["\n</parameter>", "</parameter>", "</function>", "<|im_end|>"]
_MIN_VALUE_TOKENS = 8
_EXACT_COUNT_MARGIN = 64


class ContextFull(Exception):
    """The next decision would not fit in the model context."""


class BudgetExceeded(Exception):
    """The time budget of the current sample ran out."""


class VLLMClient:
    def __init__(self, url: str, api_key: str = "local", model: str = "llm"):
        self.url, self.api_key, self.model = url.rstrip("/"), api_key, model

    def _open(self, path: str, payload: dict | None, timeout: float) -> dict:
        request = urllib.request.Request(
            self.url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    def ready(self) -> bool:
        try:
            self._open("/v1/models", None, timeout=3)
            return True
        except (OSError, ValueError):
            return False

    def complete(self, prompt: str, max_tokens: int, deadline: float, retries: int = 3, **params: Any) -> str:
        """Greedy completion. `deadline` is a `time.monotonic()` value; crossing it raises BudgetExceeded."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 0,
            **params,
        }
        for attempt in range(1, retries + 1):
            remaining = deadline - time.monotonic()
            if remaining < 0.5:
                raise BudgetExceeded
            try:
                return self._open("/v1/completions", payload, timeout=remaining)["choices"][0]["text"]
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == retries:  # a malformed request will not fix itself
                    raise
            except OSError:
                if time.monotonic() + 1 >= deadline:
                    raise BudgetExceeded from None
                if attempt == retries:
                    raise
            time.sleep(min(attempt, max(0.0, (deadline - time.monotonic()) / 2)))
        raise AssertionError("unreachable")


class TokenCounter:
    """Token counts for texts that keep growing by appending.

    Every decision re-sends the whole step, and tokenizing 5-10k tokens each time is wasted CPU. Only the appended
    part is tokenized; an exact count is taken when the estimate comes close to the limit that matters.
    """

    def __init__(self, tokenizer, limit: int):
        self.tokenizer, self.limit = tokenizer, limit
        self._text, self._count = "", 0

    def count(self, text: str) -> int:
        if self._text and text.startswith(self._text):
            count = self._count + count_tokens(self.tokenizer, text[len(self._text) :])
            if count + _EXACT_COUNT_MARGIN + AgentConfig.max_value_tokens > self.limit:
                count = count_tokens(self.tokenizer, text)
        else:
            count = count_tokens(self.tokenizer, text)
        self._text, self._count = text, count
        return count


class VLLMDecider:
    """Answers agent questions with the served model."""

    def __init__(self, client: VLLMClient, tokenizer, token_ids: dict[str, int], config: AgentConfig, deadline: float):
        self.client, self.token_ids, self.config, self.deadline = client, token_ids, config, deadline
        self.counter = TokenCounter(tokenizer, config.context_limit)
        self.requests = 0

    @staticmethod
    def label_token_ids(tokenizer) -> dict[str, int]:
        words = [*single_token_labels(tokenizer), YES, NO]
        return {w: tokenizer(" " + w, add_special_tokens=False).input_ids[0] for w in words}

    def choose(self, text: str, labels: Sequence[str], options: Sequence[Any], kind: Kind, param: str | None) -> str:
        if self.counter.count(text) + 1 > self.config.context_limit:
            raise ContextFull(param or "tool")
        self.requests += 1
        allowed = [self.token_ids[label] for label in labels]
        label = self.client.complete(text, 1, self.deadline, allowed_token_ids=allowed).strip()
        if label not in labels:
            raise RuntimeError(f"server ignored allowed_token_ids: got {label!r}")
        return label

    def write(self, text: str, param: str) -> str:
        room = self.config.context_limit - self.counter.count(text)
        if room < _MIN_VALUE_TOKENS:
            raise ContextFull(param)
        self.requests += 1
        return self.client.complete(text, min(self.config.max_value_tokens, room), self.deadline, stop=_VALUE_STOPS)


class VLLMServer:
    """A local vLLM process, started on demand and stopped with the context manager."""

    def __init__(
        self, binary: str, model_dir: Path, port: int, gpu_fraction: float, context_limit: int, log_path: Path
    ):
        self.client = VLLMClient(f"http://127.0.0.1:{port}")
        self._log_path = log_path
        self._process: subprocess.Popen | None = None
        self._command = [
            *(binary, "serve", str(model_dir), "--served-model-name", self.client.model),
            *("--host", "127.0.0.1", "--port", str(port), "--api-key", self.client.api_key),
            *("--max-model-len", str(context_limit), "--gpu-memory-utilization", str(gpu_fraction)),
            *("--max-num-seqs", "8", "--seed", "0", "--enable-prefix-caching"),
        ]

    def start(self, timeout: float = 900) -> None:
        # vLLM lives in its own virtualenv, so the variables of ours must not leak into it.
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
        env |= {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
        with open(self._log_path, "w") as log:
            self._process = subprocess.Popen(
                self._command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
            )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"vLLM exited early:\n{self._log_path.read_text(errors='replace')[-3000:]}")
            if self.client.ready():
                return
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"vLLM not ready after {timeout:.0f}s, see {self._log_path}")

    def stop(self) -> None:
        if self._process is None or self._process.poll() is not None:
            return
        os.killpg(self._process.pid, signal.SIGTERM)
        try:
            self._process.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(self._process.pid, signal.SIGKILL)
            self._process.wait()

    def __enter__(self) -> VLLMServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
