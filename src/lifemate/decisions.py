"""One agent step expressed as a chain of single-token decisions.

Instead of letting a 4B model write JSON, every step asks short multiple-choice questions whose answer is exactly
one token, restricted to the valid options:

    [Q1] which tool next?            -> one label (tool / ask the user / stop)
    [Q2] fill this optional field?   -> yes / no
    [Q2] which id / enum value?      -> one label, ids coming only from tool results already seen
    free-text values                 -> generated, stopping at the end of the parameter

Tool names, enum values and argument keys are therefore valid by construction. `run_step` is used both to build the
training set (with `GoldDecider`) and at inference (with `VLLMDecider`), so the two prompts cannot drift apart.
"""

from __future__ import annotations

import json
import random
import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from .catalog import ASK_TOOL, Catalog, Tool, canonical_args, param_kind, properties, required

STOP = "DỪNG"
YES, NO = "có", "không"
ANSWER = "Đáp án:"
VALUE_END = "\n</parameter>"
_CALL_END = "</function>\n</tool_call>"

_ASK_DESCRIPTION = "Hỏi lại người dùng thông tin bắt buộc còn thiếu rồi dừng"
_STOP_DESCRIPTION = "Đã xong hoặc không cần gọi tool nào nữa"
_MAX_TOOL_DESC = 40
_MAX_PARAM_DESC = 120
_MAX_CANDIDATES = 32
_BARE_OPTIONS_ABOVE = 13_000  # prompt tokens beyond which tool descriptions are dropped from Q1


class Kind(Enum):
    """What a multiple-choice question decides."""

    TOOL = "tool"  # options: tool names, plus STOP
    PRESENT = "present"  # options: True / False, whether to fill an optional parameter
    VALUE = "value"  # options: the possible values of a parameter


class Decider(Protocol):
    def choose(self, text: str, labels: Sequence[str], options: Sequence[Any], kind: Kind, param: str | None) -> str:
        """Return the label of the chosen option; `labels[i]` stands for `options[i]`."""

    def write(self, text: str, param: str) -> str:
        """Generate the value of a free-text parameter."""


@dataclass(frozen=True)
class Step:
    """Outcome of one step. `name is None` means the agent decided to stop."""

    name: str | None
    arguments: dict[str, Any]
    text: str

    @property
    def call(self) -> dict:
        return {"name": self.name, "arguments": self.arguments}


def single_token_labels(tokenizer) -> list[str]:
    """A, B, ..., a, b, ..., AA, AB, ...: those that encode to exactly one token after a space."""
    upper = string.ascii_uppercase
    labels = [*upper, *string.ascii_lowercase, *(a + b for a in upper for b in upper)]
    return [x for x in labels if len(tokenizer(" " + x, add_special_tokens=False).input_ids) == 1]


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def _shorten(text: str | None, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _render_value(value: Any) -> str:
    """Same rendering as the Qwen chat template: raw strings, JSON containers, Python scalars."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def parse_value(text: str, schema: dict) -> Any:
    kind = schema.get("type")
    if kind == "string":
        return text
    if kind == "boolean" and text.strip().lower() in ("true", "false"):
        return text.strip().lower() == "true"
    try:
        return json.loads(text)
    except ValueError:
        return text


# ---------------------------------------------------------------- candidate ids


def _singular(collection: str) -> str:
    if collection.endswith("ies"):
        return collection[:-3] + "y"
    return collection.removesuffix("s")


def _walk_dicts(value: Any, parent: str | None = None):
    if isinstance(value, dict):
        yield value, parent
        for key, item in value.items():
            yield from _walk_dicts(item, key)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dicts(item, parent)


def _summary(record: dict, skip: str) -> str:
    fields = [
        _shorten(str(v), 32)
        for k, v in record.items()
        if k not in ("id", skip) and not isinstance(v, (dict, list, bool)) and v not in (None, "")
    ]
    return ", ".join(fields[:3])


def candidate_ids(ref: str, results: Sequence[tuple[str, Any]]) -> dict[str, str]:
    """Ids (with a short description) valid for an `x-ref` such as "contacts.contacts".

    Ids come only from tool results already in the conversation, which rules out invented ids. Records of the
    referenced collection win; otherwise fall back to the same app, then to any id seen.
    """
    app, collection = ref.split(".", 1)
    singular = _singular(collection)
    foreign_key = f"{singular}_id"
    exact, same_app, anywhere = [], [], []
    for tool_name, result in results:
        for record, parent in _walk_dicts(result):
            if isinstance(record.get(foreign_key), str):
                exact.append((record[foreign_key], _summary(record, foreign_key)))
            if isinstance(record.get("id"), str):
                candidate = (record["id"], _summary(record, "id"))
                anywhere.append(candidate)
                if tool_name.split(".")[0] == app:
                    same_app.append(candidate)
                    if parent in (collection, singular, "item"):
                        exact.append(candidate)
    unique: dict[str, str] = {}
    for identifier, summary in exact or same_app or anywhere:
        unique.setdefault(identifier, summary)
    return dict(list(unique.items())[-_MAX_CANDIDATES:])


# ---------------------------------------------------------------- the step


class _StepWriter:
    """Accumulates the step text while asking the decider."""

    def __init__(self, text: str, decider: Decider, labels: Sequence[str], rng: random.Random | None):
        self.text, self.decider, self.labels, self.rng = text, decider, labels, rng

    def _ask(self, question: str, labels: Sequence[str], options: Sequence[Any], kind: Kind, param: str | None) -> Any:
        self.text += question
        label = self.decider.choose(self.text, labels, options, kind, param)
        self.text += f" {label}\n"
        return options[labels.index(label)]

    def pick(self, title: str, options: dict[Any, str], kind: Kind, param: str | None = None) -> Any:
        """Ask for one of `options`, a mapping from value to the text shown for it."""
        values = list(options)
        if self.rng is not None:
            self.rng.shuffle(values)
        if len(values) > len(self.labels):
            raise ValueError(f"{len(values)} options but only {len(self.labels)} single-token labels")
        labels = self.labels[: len(values)]
        lines = [title, *(f"{label}) {options[value]}" for label, value in zip(labels, values)), ANSWER]
        return self._ask("\n".join(lines), labels, values, kind, param)

    def yes_no(self, title: str, kind: Kind, param: str) -> bool:
        return self._ask(f"{title}\n{ANSWER}", [YES, NO], [True, False], kind, param)


def run_step(
    prompt: str,
    tools: list[Tool],
    catalog: Catalog,
    results: Sequence[tuple[str, Any]],
    labels: Sequence[str],
    decider: Decider,
    tokenizer,
    rng: random.Random | None = None,
) -> Step:
    """Decide the next tool call. `rng` shuffles the options, for training only."""
    out = _StepWriter(prompt, decider, labels, rng)

    descriptions = {ASK_TOOL: _ASK_DESCRIPTION} | {t["name"]: t.get("description", "") for t in tools}
    descriptions[STOP] = _STOP_DESCRIPTION
    names = [t["name"] for t in tools if t["name"] != ASK_TOOL] + [ASK_TOOL, STOP]
    if count_tokens(tokenizer, prompt) > _BARE_OPTIONS_ABOVE:
        options = {n: n for n in names}
    else:
        options = {n: f"{n} – {_shorten(descriptions[n], _MAX_TOOL_DESC)}" for n in names}
    name = out.pick("[Q1] Bước tiếp theo là gì?", options, Kind.TOOL)
    if name == STOP:
        return Step(None, {}, out.text)

    tool = catalog.get(name)
    needed = required(tool)
    picked: dict[str, Any] = {}
    free: dict[str, dict] = {}
    for param, schema in properties(tool).items():
        if param not in needed:
            desc = _shorten(schema.get("description"), _MAX_PARAM_DESC)
            if not out.yes_no(f"[Q2] {name}: điền tham số {param}{f' ({desc})' if desc else ''}?", Kind.PRESENT, param):
                continue
        kind = param_kind(schema)
        title = f"[Q2] {name}: {param} = ?"
        if kind == "bool":
            picked[param] = out.yes_no(f"[Q2] {name}: {param} = true?", Kind.VALUE, param)
        elif kind == "enum":
            picked[param] = out.pick(title, {v: _render_value(v) for v in schema["enum"]}, Kind.VALUE, param)
        elif kind == "ref" and (candidates := candidate_ids(schema["x-ref"], results)):
            options = {i: f"{i} ({summary})" if summary else i for i, summary in candidates.items()}
            picked[param] = out.pick(title, options, Kind.VALUE, param)
        else:
            free[param] = schema

    out.text += f"<tool_call>\n<function={name}>\n"
    for param, value in canonical_args(picked, tool).items():
        out.text += f"<parameter={param}>\n{_render_value(value)}{VALUE_END}\n"
    arguments = dict(picked)
    for param in canonical_args(free, tool):
        out.text += f"<parameter={param}>\n"
        value = decider.write(out.text, param)
        out.text += f"{value}{VALUE_END}\n"
        arguments[param] = parse_value(value, free[param])
    out.text += _CALL_END
    return Step(name, canonical_args(arguments, tool), out.text)


# ---------------------------------------------------------------- training labels


class UnreachableGold(Exception):
    """The labelled answer is not among the options, so the step cannot be used for training."""


class GoldDecider:
    """Answers from a labelled call and records where the training loss applies.

    Spans are character offsets: `choice` marks a label token scored against the other options, `text` marks a
    generated value scored with ordinary cross-entropy.
    """

    def __init__(self, gold_call: dict | None):
        self.gold = gold_call  # None: the right decision is to stop
        self.spans: list[dict] = []

    def choose(self, text: str, labels: Sequence[str], options: Sequence[Any], kind: Kind, param: str | None) -> str:
        if kind is Kind.TOOL:
            wanted = STOP if self.gold is None else self.gold["name"]
        elif kind is Kind.PRESENT:
            wanted = param in self.gold["arguments"]
        else:
            wanted = self.gold["arguments"].get(param)
        if wanted not in options:
            raise UnreachableGold(f"{param or 'tool'}={wanted!r} is not an option")
        label = labels[options.index(wanted)]
        self.spans.append({"type": "choice", "pos": len(text), "labels": list(labels), "gold": label})
        return label

    def write(self, text: str, param: str) -> str:
        value = _render_value(self.gold["arguments"][param])
        self.spans.append({"type": "text", "start": len(text), "end": len(text) + len(value) + len(VALUE_END)})
        return value
