"""Train / validation splits with whole apps held out.

`val_ood` holds every sample that calls one of a few mid-frequency apps, a proxy for the apps that appear only in the
test set. `val_in` is a random 10% of the rest.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from lifemate.catalog import app_of

_CORE_APPS = {"contacts", "sms", "calendar", "smart_home", "weather", "phone", "sys"}


def gold_apps(sample: dict) -> set[str]:
    return {app_of(c["name"]) for c in sample["label"]["tool_calls"]}


@dataclass(frozen=True)
class Splits:
    train: list[dict]
    val_in: list[dict]
    val_ood: list[dict]
    held_out_apps: set[str]


def load_splits(data: Path) -> Splits:
    """Deterministic for a given `train.jsonl`; labels whose own calls failed are dropped."""
    with open(data / "train" / "train.jsonl", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    called = {s["id"]: gold_apps(s) for s in samples}

    frequency = Counter(app for apps in called.values() for app in apps)
    pool = sorted(
        a for a, n in frequency.items() if 0.01 * len(samples) <= n <= 0.06 * len(samples) and a not in _CORE_APPS
    )
    random.Random(0).shuffle(pool)
    held_out: set[str] = set()
    ood: set[str] = set()
    for app in pool:
        if len(held_out) >= 8 or len(ood) >= 0.15 * len(samples):
            break
        held_out.add(app)
        ood |= {i for i, apps in called.items() if app in apps}

    rest = sorted(set(called) - ood)
    random.Random(1).shuffle(rest)
    val_in = set(rest[: len(rest) // 10])
    usable = [s for s in samples if all(_succeeded(r) for r in s["label"].get("tool_results") or [])]
    return Splits(
        train=[s for s in usable if s["id"] not in ood | val_in],
        val_in=[s for s in samples if s["id"] in val_in],
        val_ood=[s for s in samples if s["id"] in ood],
        held_out_apps=held_out,
    )


def _succeeded(result) -> bool:
    return (
        isinstance(result, dict)
        and result.get("ok") is not False
        and result.get("done") is not False
        and "error" not in result
    )
