"""Tool catalog: loading, per-sample tool lists and the two-tier text rendering used in the prompt."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

Tool = dict[str, Any]
Catalog = dict[str, Tool]

ASK_TOOL = "sys.ask_missing_info"
_TYPE_NAMES = {
    "string": "str",
    "integer": "int",
    "number": "num",
    "boolean": "bool",
    "array": "list",
    "object": "obj",
}


def load_apps(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["apps"]


def index_tools(apps: Iterable[dict]) -> Catalog:
    return {tool["name"]: tool for app in apps for tool in app["tools"]}


def app_of(tool_name: str) -> str:
    return tool_name.rpartition(".")[0]


def installed_apps(sample: dict) -> list[str]:
    return [app for app in sample["context"]["installed_apps"] if app != "sys"]


def available_tools(sample: dict, catalog: Catalog) -> list[Tool]:
    """Tools of the apps installed for this sample, always including the clarification tool."""
    names = [n for app in sample["context"]["installed_apps"].values() for n in app["tools"]]
    if ASK_TOOL not in names:
        names.append(ASK_TOOL)
    return [catalog[n] for n in names if n in catalog]


def properties(tool: Tool | None) -> dict[str, dict]:
    return ((tool or {}).get("parameters") or {}).get("properties") or {}


def required(tool: Tool | None) -> set[str]:
    return set(((tool or {}).get("parameters") or {}).get("required") or [])


def param_kind(schema: dict) -> str:
    """How a parameter is filled: picked from ids / enum / yes-no, or written freely by the model."""
    if "x-ref" in schema:
        return "ref"
    if "enum" in schema:
        return "enum"
    if schema.get("type") == "boolean":
        return "bool"
    return "free"


def canonical_args(args: dict, tool: Tool | None) -> dict:
    """Order arguments as the model emits them: picked values, then required text, then optional text."""
    needed = required(tool)
    order = {
        name: (param_kind(s) == "free", param_kind(s) == "free" and name not in needed, i)
        for i, (name, s) in enumerate(properties(tool).items())
    }
    return {k: args[k] for k in sorted(args, key=lambda k: order.get(k, (True, True, 10**6)))}


def _squash(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _param_line(name: str, schema: dict, is_required: bool) -> str:
    kind = _TYPE_NAMES.get(schema.get("type"), schema.get("type") or "str")
    if schema.get("type") == "array":
        kind = f"list[{_TYPE_NAMES.get((schema.get('items') or {}).get('type'), 'str')}]"
    if "enum" in schema:
        kind = "|".join(map(str, schema["enum"]))
    if "x-ref" in schema:
        kind = f"id←{schema['x-ref']}"
    desc = _squash(schema.get("description"))
    return f"{name}{'' if is_required else '?'}: {kind}" + (f" — {desc}" if desc else "")


def render_tools(tools: list[Tool], detailed_apps: set[str] | None = None) -> str:
    """Compact text catalog grouped by app.

    Apps in `detailed_apps` get full schemas; the others are listed by tool name only, so an app missed by
    retrieval stays callable. `None` renders every app in full.
    """
    by_app: dict[str, list[Tool]] = {}
    for tool in tools:
        by_app.setdefault(app_of(tool["name"]), []).append(tool)

    detailed, brief = [], []
    for app, app_tools in by_app.items():
        short_names = [t["name"].split(".", 1)[-1] for t in app_tools]
        if detailed_apps is not None and app not in detailed_apps and app != "sys":
            brief.append(f"[{app}] " + ", ".join(short_names))
            continue
        detailed.append(f"[{app}]")
        for tool, short_name in zip(app_tools, short_names):
            needed = required(tool)
            detailed.append(f"- {short_name}: {_squash(tool.get('description'))}")
            detailed += [f"    · {_param_line(k, s, k in needed)}" for k, s in properties(tool).items()]
            one_of = (tool.get("parameters") or {}).get("x-one-of")
            if one_of:
                detailed.append("    · một trong: " + " / ".join(", ".join(group) for group in one_of))
    if brief:
        detailed.append("# Các app khác (chỉ tên tool; cần tool này thì vẫn gọi được)")
    return "\n".join(detailed + brief)
