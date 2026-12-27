"""Turn labelled conversations into step-by-step decision examples for the tool model.

python training/build_tool_data.py --data data --retriever saved_models/retriever --output data/tool_model

Each example is {"id", "text", "spans"}: the exact prompt the agent sees at inference, the gold decisions, and the
character spans that receive a loss. Past assistant turns are replayed as extra samples.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from splits import gold_apps, load_splits

from lifemate.catalog import Catalog, app_of, available_tools, canonical_args, index_tools, installed_apps, load_apps
from lifemate.conversation import Conversation
from lifemate.decisions import ASK_TOOL, GoldDecider, UnreachableGold, run_step
from lifemate.retrieval import AppRetriever, load_encoder

TOKENIZER = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")


def past_turns(sample: dict) -> Iterator[dict]:
    """Every answered user turn of the history as a sample of its own, including turns that needed no tool."""
    history = sample["history"]
    for i, turn in enumerate(history):
        if turn["role"] == "assistant" and i > 0 and history[i - 1]["role"] == "user":
            yield sample | {
                "id": f"{sample['id']}#h{i}",
                "history": history[: i - 1],
                "audio_text": history[i - 1].get("audio_text", ""),
                "label": {
                    "tool_calls": turn.get("tool_calls") or [],
                    "tool_results": turn.get("tool_results") or [],
                },
            }


def step_examples(
    sample: dict,
    catalog: Catalog,
    labels: list[str],
    tokenizer,
    rng: random.Random | None = None,
    detailed_apps: set[str] | None = None,
) -> Iterator[dict]:
    """One example per gold call, then one where the right answer is to stop."""
    conversation, tools = Conversation(sample), available_tools(sample, catalog)
    calls, results = sample["label"]["tool_calls"], sample["label"]["tool_results"]
    asks_user = bool(calls) and calls[-1]["name"] == ASK_TOOL  # the agent stops by itself after asking
    for i, gold in enumerate(calls if asks_user else [*calls, None]):
        prompt, decider = conversation.render(tokenizer, tools, detailed_apps), GoldDecider(gold)
        try:
            step = run_step(prompt, tools, catalog, conversation.results, labels, decider, tokenizer, rng)
            yield {"id": sample["id"], "step": i, "text": step.text, "spans": decider.spans}
        except UnreachableGold:
            pass
        if gold is not None:
            arguments = canonical_args(gold["arguments"], catalog.get(gold["name"]))
            conversation.add_call({"name": gold["name"], "arguments": arguments}, results[i])


def visible_apps(sample: dict, retriever: AppRetriever, decoys: int, rng: random.Random) -> set[str]:
    """Retrieved apps plus the gold ones, plus random decoys so extra schemas do not suggest an answer."""
    keep = retriever.select(sample) | gold_apps(sample)
    keep |= {app_of(c["name"]) for t in sample["history"] for c in t.get("tool_calls") or []}
    others = [a for a in installed_apps(sample) if a not in keep]
    return keep | set(rng.sample(others, min(decoys, len(others))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="directory containing train/")
    parser.add_argument("--retriever", type=Path, required=True, help="fine-tuned app encoder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoys", type=int, default=2)
    parser.add_argument("--full-catalog", type=float, default=0.25, help="share of samples shown every schema")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from lifemate.decisions import single_token_labels

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    labels = single_token_labels(tokenizer)
    apps = load_apps(args.data / "train" / "train_tools_catalog.json")
    catalog = index_tools(apps)
    retriever = AppRetriever(apps, load_encoder(args.retriever))
    splits = load_splits(args.data)
    args.output.mkdir(parents=True, exist_ok=True)

    train = [s for sample in splits.train for s in (sample, *past_turns(sample))]
    train = [s for s in train if not gold_apps(s) & splits.held_out_apps]
    for name, samples in (("train", train), ("val_in", splits.val_in), ("val_ood", splits.val_ood)):
        rng = random.Random(args.seed)
        spans: Counter[str] = Counter()
        count = 0
        with open(args.output / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for sample in samples:
                if name != "train":  # validation prompts look exactly like inference prompts
                    detailed, shuffle = retriever.select(sample), None
                else:
                    full = rng.random() < args.full_catalog
                    detailed = None if full else visible_apps(sample, retriever, args.decoys, rng)
                    shuffle = rng
                for example in step_examples(sample, catalog, labels, tokenizer, shuffle, detailed):
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
                    spans.update(s["type"] for s in example["spans"])
                    count += 1
        print(f"{name}: {len(samples)} samples -> {count} examples, {dict(spans)}")


if __name__ == "__main__":
    main()
