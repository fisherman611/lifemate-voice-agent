"""A miniature phone (contacts, SMS, lights) and a word-level tokenizer: no downloads, no competition data."""

import copy
import re
from types import SimpleNamespace

import pytest


class WordTokenizer:
    """Splits into words with their leading space, so " A" is one token as with the real tokenizer."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[hash(t) for t in re.findall(r" ?\w+|\s|[^\w\s]", text)])

    def apply_chat_template(self, messages, **_):
        lines = [f"<{m['role']}>{m['content']}{m.get('tool_calls', '')}" for m in messages]
        return "\n".join(lines) + "\n<assistant>"


def tool(name, description, kind, properties, required=()):
    parameters = {"type": "object", "properties": properties, "required": list(required)}
    return {
        "name": name,
        "app": name.split(".")[0],
        "description": description,
        "kind": kind,
        "parameters": parameters,
    }


TEXT = {"type": "string"}
APPS = [
    {
        "id": "contacts",
        "name_vi": "Danh bạ",
        "description": "Danh bạ điện thoại",
        "tools": [tool("contacts.search", "Tìm người", "read", {"query": TEXT}, ["query"])],
    },
    {
        "id": "sms",
        "name_vi": "Tin nhắn",
        "description": "Gửi tin nhắn SMS",
        "tools": [
            tool(
                "sms.send",
                "Gửi tin nhắn",
                "write",
                {"text": TEXT, "contact_id": {"type": "string", "x-ref": "contacts.contacts"}},
                ["contact_id", "text"],
            )
        ],
    },
    {
        "id": "smart_home",
        "name_vi": "Nhà thông minh",
        "description": "Điều khiển đèn",
        "tools": [
            tool(
                "smart_home.light_set",
                "Bật tắt đèn",
                "write",
                {"power": {"type": "string", "enum": ["on", "off"]}, "brightness": {"type": "integer"}},
                ["power"],
            )
        ],
    },
    {
        "id": "events",
        "name_vi": "Vé sự kiện",
        "description": "Tìm sự kiện",
        "tools": [tool("events.search", "Tìm sự kiện", "read", {"query": TEXT})],
    },
    {
        "id": "sys",
        "tools": [
            tool(
                "sys.ask_missing_info",
                "Hỏi lại",
                "meta",
                {"tool_name": TEXT, "params": {"type": "array"}},
                ["tool_name"],
            )
        ],
    },
]


class FakeEnv:
    """Same interface as the organisers' ToolEnv."""

    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        known = {t["name"] for app in APPS for t in app["tools"]}
        return {"ok": True} if name in known else {"ok": False, "error": "unknown tool"}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        if name == "contacts.search":
            people = [{"id": "ct_1", "name": "Lan"}, {"id": "ct_2", "name": "Lan Anh"}]
            return {"ok": True, "contacts": people}
        if name == "events.search":
            return {"ok": True, "events": [] if "query" in arguments else [{"id": "ev_1", "title": "Hoà nhạc"}]}
        return {"ok": True}

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        return f"state-{len(self.calls)}"


@pytest.fixture
def tokenizer():
    return WordTokenizer()


@pytest.fixture
def apps():
    return copy.deepcopy(APPS)


@pytest.fixture
def env():
    return FakeEnv()


@pytest.fixture
def sample():
    installed = {a["id"]: {"tools": [t["name"] for t in a["tools"]]} for a in APPS if a["id"] != "sys"}
    return {
        "id": "demo",
        "audio": "audio/demo/demo.wav",
        "audio_text": "Nhắn Lan là tôi về muộn",
        "history": [],
        "context": {
            "current_time": "2026-11-28T18:30:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": installed,
        },
    }
