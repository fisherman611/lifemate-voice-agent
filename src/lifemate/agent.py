"""The agent loop: decide a step, validate it, execute it, feed the result back, repeat."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from .catalog import ASK_TOOL, Catalog, app_of, available_tools, index_tools, properties, required
from .config import AgentConfig
from .conversation import Conversation
from .decisions import Decider, run_step, single_token_labels
from .llm import BudgetExceeded, ContextFull, VLLMClient, VLLMDecider
from .retrieval import AppRetriever


class ToolEnv(Protocol):
    """The part of the organisers' `zaic_tools.ToolEnv` that is allowed at inference."""

    def validate(self, name: str, arguments: dict) -> dict: ...
    def call(self, name: str, arguments: dict) -> dict: ...
    def get_tool_calls(self) -> list[dict]: ...
    def get_state_hash(self) -> str: ...


@dataclass
class AgentResult:
    tool_calls: list[dict] = field(default_factory=list)
    state_hash: str = ""
    steps: int = 0
    invalid_calls: int = 0
    stop_reason: str = "max_steps"


def relax_empty_search(call: dict, result: Any, catalog: Catalog) -> dict | None:
    """Broaden a search that found nothing by dropping its optional text filters.

    An empty result usually means the ASR misheard the query ("SlimKey" -> "slim cây"); listing more items lets the
    model pick the intended one. Contacts are excluded because a wrong person is worse than asking again.
    """
    tool = catalog.get(call["name"]) or {}
    if tool.get("kind") != "read" or tool.get("app") == "contacts":
        return None
    if not isinstance(result, dict) or not result.get("ok"):
        return None
    lists = [v for v in result.values() if isinstance(v, list)]
    if not lists or any(lists):
        return None
    schemas, needed = properties(tool), required(tool)

    def is_optional_text(param: str, value: Any) -> bool:
        schema = schemas.get(param, {})
        return (
            isinstance(value, str)
            and param not in needed
            and schema.get("type") == "string"
            and "enum" not in schema
            and not param.endswith("id")
        )

    kept = {k: v for k, v in call["arguments"].items() if not is_optional_text(k, v)}
    return None if kept == call["arguments"] else {"name": call["name"], "arguments": kept}


class Agent:
    def __init__(
        self,
        apps: list[dict],
        tokenizer,
        client: VLLMClient,
        retriever: AppRetriever | None = None,
        config: AgentConfig = AgentConfig(),
    ):
        self.catalog = index_tools(apps)
        self.tokenizer, self.client, self.retriever, self.config = tokenizer, client, retriever, config
        self.labels = single_token_labels(tokenizer)
        self._token_ids = VLLMDecider.label_token_ids(tokenizer)

    def make_decider(self, deadline: float) -> Decider:
        return VLLMDecider(self.client, self.tokenizer, self._token_ids, self.config, deadline)

    def run(
        self,
        sample: dict,
        env: ToolEnv,
        transcripts: dict[str, str] | None = None,
        elapsed: float = 0.0,
        decider: Decider | None = None,
    ) -> AgentResult:
        """Solve one sample. `elapsed` is the time already spent on it (speech recognition).

        Whatever happens, the calls already executed are returned: a partial answer can still score.
        """
        deadline = time.monotonic() + self.config.time_budget - elapsed - self.config.budget_margin
        result = AgentResult()
        try:
            decider = decider or self.make_decider(deadline)
            self._loop(sample, env, transcripts, decider, deadline, result)
        except BudgetExceeded:
            result.stop_reason = "time_budget"
        except ContextFull:
            result.stop_reason = "context_limit"
        except Exception as error:  # one broken sample must not abort the whole run
            result.stop_reason = f"error: {type(error).__name__}: {error}"
        result.tool_calls, result.state_hash = env.get_tool_calls(), env.get_state_hash()
        return result

    def _loop(
        self,
        sample: dict,
        env: ToolEnv,
        transcripts: dict[str, str] | None,
        decider: Decider,
        deadline: float,
        result: AgentResult,
    ) -> None:
        conversation = Conversation(sample, transcripts)
        tools = available_tools(sample, self.catalog)
        detailed = self.retriever.select(sample, transcripts) if self.retriever else None
        repeats: Counter[str] = Counter()
        broadened: set[str] = set()

        def execute(call: dict) -> Any:
            output = env.call(call["name"], call["arguments"])
            conversation.add_call(call, output)
            return output

        while result.steps < self.config.max_steps:
            if time.monotonic() > deadline:
                raise BudgetExceeded
            result.steps += 1
            prompt = conversation.render(self.tokenizer, tools, detailed)
            step = run_step(prompt, tools, self.catalog, conversation.results, self.labels, decider, self.tokenizer)
            if step.name is None:
                result.stop_reason = "done"
                return

            call = step.call
            check = env.validate(call["name"], call["arguments"])
            if not check["ok"]:  # never executed, so it does not count as a submitted call
                conversation.add_rejected_call(call, {"ok": False, "error": check["error"]})
                result.invalid_calls += 1
                if result.invalid_calls >= self.config.max_invalid_calls:
                    result.stop_reason = "invalid_calls"
                    return
                continue

            output = execute(call)
            if detailed is not None:
                detailed = detailed | {app_of(call["name"])}
            if call["name"] == ASK_TOOL:
                result.stop_reason = "asked_user"
                return

            if self.config.retry_empty_search and call["name"] not in broadened:
                broader = relax_empty_search(call, output, self.catalog)
                if broader and env.validate(broader["name"], broader["arguments"])["ok"]:
                    broadened.add(call["name"])
                    execute(broader)

            signature = json.dumps(call, ensure_ascii=False)
            repeats[signature] += 1
            if repeats[signature] >= self.config.max_repeated_calls:
                result.stop_reason = "repeated_call"
                return
