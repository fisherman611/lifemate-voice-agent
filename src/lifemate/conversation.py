"""Chat history: system prompt, previous turns, and the tool calls made while solving the current turn.

Prompts stay in Vietnamese because the fine-tuned model was trained on exactly this text.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import PurePosixPath
from typing import Any

from .catalog import Tool, render_tools

MAX_LIST_ITEMS = 20  # longer tool results are clipped to protect the context window
_WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
_DAY_NAMES = {0: "hôm nay", 1: "ngày mai", 2: "ngày kia"}

SYSTEM_PROMPT = """Bạn là LifeMate, trợ lý ảo trên điện thoại. Thực hiện YÊU CẦU CUỐI của người dùng bằng cách gọi tool; các lượt trước chỉ là ngữ cảnh, việc đã làm ở đó không làm lại.

Luật:
- ID (contact_id, bill_id, ...) lấy từ kết quả tool hoặc lịch sử, không tự đặt. Không gọi tool đọc nếu không cần.
- Chỉ điền tham số bắt buộc và tham số người dùng nói rõ; không tự thêm tham số tuỳ chọn.
- Yêu cầu có điều kiện: kiểm tra điều kiện trước, chỉ làm khi đúng. Làm hết MỌI việc được yêu cầu rồi mới dừng.
- sys.ask_missing_info chỉ khi một tham số bắt buộc không thể xác định (nhiều người trùng tên, thiếu số tiền/giờ...). Không gọi tool nếu yêu cầu ngoài khả năng app, người dùng đổi ý/huỷ, hoặc chỉ chào hỏi.
- Thời điểm: ISO-8601 đủ giây và múi giờ (2026-11-11T05:30:00+07:00); ngày: YYYY-MM-DD; tiền: số nguyên đồng (hai triệu tám = 2800000). Tin nhắn/ghi chú/tiêu đề: ngắn gọn, giữ đủ ý người dùng.

{time_block}

Người dùng: {name}. Nhà: {home}. Nơi làm việc: {work}. Thành phố: {city}. Vị trí: lat {lat}, lng {lng}."""


def audio_id(audio_path: str) -> str:
    """Utterance id: the WAV file name without extension."""
    return PurePosixPath(audio_path).name[:-4]


def user_text(turn: dict, transcripts: dict[str, str] | None) -> str:
    """Text of a user turn in the history: the ASR transcript at inference, the gold text otherwise."""
    if transcripts is None or not turn.get("audio"):
        return turn.get("audio_text") or ""
    return transcripts.get(audio_id(turn["audio"])) or ""


def request_text(sample: dict, transcripts: dict[str, str] | None) -> str:
    """Text of the final request, the one the agent must act on."""
    if transcripts is None:
        return sample.get("audio_text") or ""
    return transcripts.get(sample["id"]) or ""


def _time_block(context: dict) -> str:
    """Current time plus an 8-day calendar, so the model never has to do weekday arithmetic."""
    now = dt.datetime.fromisoformat(context["current_time"])
    offset = now.strftime("%z")
    days = []
    for k in range(8):
        day = now.date() + dt.timedelta(days=k)
        days.append(f"{_DAY_NAMES.get(k, f'+{k} ngày')}: {_WEEKDAYS[day.weekday()]} {day.isoformat()}")
    return (
        f"Bây giờ là {now.strftime('%H:%M')} {_WEEKDAYS[now.weekday()]}, ngày {now.date().isoformat()} "
        f"(múi giờ {context.get('timezone', '')}, offset {offset[:3]}:{offset[3:]}).\n"
        "Lịch: " + "; ".join(days) + "."
    )


def _clip(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if isinstance(item, list) and len(item) > MAX_LIST_ITEMS:
                out[key] = [_clip(x) for x in item[:MAX_LIST_ITEMS]]
                out[f"{key}_omitted"] = len(item) - MAX_LIST_ITEMS
            else:
                out[key] = _clip(item)
        return out
    if isinstance(value, list):
        return [_clip(x) for x in value]
    return value


def _call_message(calls: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments", {})}} for c in calls
        ],
    }


def _result_message(result: Any) -> dict:
    return {"role": "tool", "content": json.dumps(_clip(result), ensure_ascii=False, separators=(",", ":"))}


class Conversation:
    """Messages of one sample plus every (tool, result) pair seen so far, the source of candidate ids."""

    def __init__(self, sample: dict, transcripts: dict[str, str] | None = None):
        context = sample["context"]
        profile, location = context.get("user_profile", {}), context.get("location", {})
        self._system = SYSTEM_PROMPT.format(
            time_block=_time_block(context),
            name=profile.get("name", ""),
            home=profile.get("home_address", ""),
            work=profile.get("work_address", ""),
            city=profile.get("city", ""),
            lat=location.get("lat", ""),
            lng=location.get("lng", ""),
        )
        self.messages: list[dict] = []
        self.results: list[tuple[str, Any]] = []
        for turn in sample["history"]:
            if turn["role"] == "user":
                self.messages.append({"role": "user", "content": user_text(turn, transcripts)})
                continue
            calls, results = turn.get("tool_calls") or [], turn.get("tool_results") or []
            if calls:
                self.messages.append(_call_message(calls))
                self.messages += [_result_message(r) for r in results]
                self.results += [(c["name"], r) for c, r in zip(calls, results)]
            self.messages.append({"role": "assistant", "content": turn.get("text", "")})
        self.messages.append({"role": "user", "content": request_text(sample, transcripts)})

    def add_call(self, call: dict, result: Any) -> None:
        """Record an executed call; its result may supply ids to later calls."""
        self.add_rejected_call(call, result)
        self.results.append((call["name"], result))

    def add_rejected_call(self, call: dict, error: Any) -> None:
        """Show a call that failed validation to the model without treating it as a source of ids."""
        self.messages += [_call_message([call]), _result_message(error)]

    def render(self, tokenizer, tools: list[Tool], detailed_apps: set[str] | None = None) -> str:
        """Full prompt, ending where the assistant's next step begins."""
        catalog = render_tools(tools, detailed_apps)
        system = f"{self._system}\n\n# Tools (tên đầy đủ: app.tool)\n{catalog}"
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, *self.messages],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
