"""LoRA fine-tuning of the tool model on decision examples.

python training/train_tool_model.py --model models/qwen-text --data data/tool_model --output runs/tool_model

The loss only touches decision points:
  choice  cross-entropy with label smoothing + Brier score, over the labels offered by the question
  text    ordinary cross-entropy over the generated parameter value
Logits are computed at those positions only, not for the 5-10k tokens of context.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from build_tool_data import TOKENIZER
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class Choice:
    position: int  # index whose logits predict the label
    allowed: list[int]
    target: int  # index into `allowed`


@dataclass(frozen=True)
class Example:
    ids: list[int]
    choices: list[Choice]
    text: list[tuple[int, int]]  # (position, target token)


def encode(row: dict, tokenizer, max_length: int) -> Example | None:
    encoded = tokenizer(row["text"], add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if len(ids) > max_length:
        return None
    token_at = {start: i for i, (start, _) in enumerate(offsets)}

    def label_id(label: str) -> int:
        return tokenizer(" " + label, add_special_tokens=False).input_ids[0]

    choices, text = [], []
    for span in row["spans"]:
        if span["type"] == "choice":
            index, gold = token_at.get(span["pos"], 0), label_id(span["gold"])
            if index > 0 and ids[index] == gold:
                allowed = [label_id(label) for label in span["labels"]]
                choices.append(Choice(index - 1, allowed, allowed.index(gold)))
        else:
            inside = (i for i, (start, _) in enumerate(offsets) if span["start"] <= start < span["end"])
            text += [(i - 1, ids[i]) for i in inside if i > 0]
    return Example(ids, choices, text) if choices or text else None


def decision_loss(model, example: Example, smoothing: float, brier: float) -> tuple[torch.Tensor, int]:
    """Loss of one example and how many of its choices the model already gets right."""
    base = model.get_base_model()
    ids = torch.tensor([example.ids], device=model.device)
    hidden = base.model(input_ids=ids).last_hidden_state[0]
    loss, correct = hidden.new_zeros((), dtype=torch.float32), 0
    if example.choices:
        logits = base.lm_head(hidden[[c.position for c in example.choices]]).float()
        terms = []
        for row, choice in zip(logits, example.choices):
            scores = row[choice.allowed]
            target = torch.tensor(choice.target, device=scores.device)
            error = scores.softmax(-1) - F.one_hot(target, len(choice.allowed))
            terms.append(F.cross_entropy(scores, target, label_smoothing=smoothing) + brier * error.square().sum())
            correct += int(scores.argmax() == target)
        loss = loss + torch.stack(terms).mean()
    if example.text:
        positions, targets = zip(*example.text)
        logits = base.lm_head(hidden[list(positions)]).float()
        loss = loss + F.cross_entropy(logits, torch.tensor(targets, device=logits.device))
    return loss, correct


@torch.no_grad()
def evaluate(model, examples: list[Example], brier: float) -> dict[str, float]:
    model.eval()
    results = [decision_loss(model, e, 0.0, brier) for e in examples]
    model.train()
    return {
        "loss": sum(loss.item() for loss, _ in results) / len(results),
        "choice_accuracy": sum(c for _, c in results) / max(1, sum(len(e.choices) for e in examples)),
    }


def linear_layers(model) -> list[str]:
    """Every linear layer of the decoder blocks: attention, MLP and the gated linear-attention layers."""
    return sorted(
        {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="text-only base model (export_tool_model.py strip)")
    parser.add_argument("--data", type=Path, required=True, help="output of build_tool_data.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, help="continue from an earlier adapter with a fresh schedule")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--brier", type=float, default=1.0)
    parser.add_argument("--warmup", type=float, default=0.03)
    parser.add_argument("--max-length", type=int, default=12_288)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])

    def load(name: str) -> list[Example]:
        with open(args.data / f"{name}.jsonl", encoding="utf-8") as f:
            encoded = [encode(json.loads(line), tokenizer, args.max_length) for line in f]
        examples = [e for e in encoded if e]
        print(f"{name}: {len(examples)} examples, {len(encoded) - len(examples)} dropped (too long or empty)")
        return examples

    train, validation = load("train"), load("val_in")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=args.dropout,
        target_modules=linear_layers(model),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    if args.init_adapter:
        set_peft_model_state_dict(model, load_file(args.init_adapter / "adapter_model.safetensors"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.train()

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(train) / args.accumulate)
    warmup = max(1, int(steps * args.warmup))

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, steps - warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    args.output.mkdir(parents=True, exist_ok=True)
    history: dict[str, list] = defaultdict(list)
    started, step = time.time(), 0
    for epoch in range(1, args.epochs + 1):
        order = random.Random(args.seed + epoch).sample(train, len(train))
        for start in range(0, len(order), args.accumulate):
            batch = order[start : start + args.accumulate]
            total = 0.0
            for example in batch:
                loss, _ = decision_loss(model, example, args.label_smoothing, args.brier)
                (loss / len(batch)).backward()
                total += loss.item() / len(batch)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                print(f"step {step}/{steps} loss {total:.4f} {time.time() - started:.0f}s", flush=True)
                history["train"].append({"step": step, "loss": total})
        metrics = evaluate(model, validation, args.brier)
        print(f"epoch {epoch}: {metrics}", flush=True)
        history["validation"].append({"epoch": epoch, **metrics})
        model.save_pretrained(args.output / f"epoch{epoch}")
        (args.output / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
