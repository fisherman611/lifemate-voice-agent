"""Prepare tool-model weights.

python training/export_tool_model.py strip --output models/qwen-text
python training/export_tool_model.py merge --base models/qwen-text --adapter runs/tool_model/epoch2 --output saved_models/llm

`strip` keeps only the language model of Qwen3.5-4B, which brings the whole system under the 6B-parameter limit.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_tool_data import TOKENIZER

_LANGUAGE_PREFIX = "model.language_model."


def _copy_tokenizer(source: Path, target: Path) -> None:
    for file in source.iterdir():
        is_weight_or_config = file.name.startswith(("config", "generation_config", "model.safetensors"))
        if file.suffix in (".json", ".jinja", ".txt") and not is_weight_or_config:
            shutil.copy(file, target)


def strip(output: Path) -> None:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    repo, revision = TOKENIZER
    source = Path(snapshot_download(repo, revision=revision))
    output.mkdir(parents=True, exist_ok=True)
    weight_map, parameters = {}, 0
    for shard in sorted(source.glob("*.safetensors")):
        kept = {
            "model." + name.removeprefix(_LANGUAGE_PREFIX): tensor.contiguous()
            for name, tensor in load_file(shard).items()
            if name.startswith(_LANGUAGE_PREFIX)
        }
        if not kept:
            continue
        save_file(kept, output / shard.name, metadata={"format": "pt"})
        weight_map |= dict.fromkeys(kept, shard.name)
        parameters += sum(t.numel() for t in kept.values())
    index = {"metadata": {"total_size": parameters * 2}, "weight_map": weight_map}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    config = json.loads((source / "config.json").read_text())["text_config"]
    config |= {"architectures": ["Qwen3_5ForCausalLM"], "mtp_num_hidden_layers": 0}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    _copy_tokenizer(source, output)
    print(f"{output}: {parameters / 1e9:.3f}B parameters")


def merge(base: Path, adapter: Path, output: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(output)
    _copy_tokenizer(base, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    strip_parser = commands.add_parser("strip")
    strip_parser.add_argument("--output", type=Path, required=True)
    merge_parser = commands.add_parser("merge")
    for name in ("--base", "--adapter", "--output"):
        merge_parser.add_argument(name, type=Path, required=True)
    args = vars(parser.parse_args())
    {"strip": strip, "merge": merge}[args.pop("command")](**args)


if __name__ == "__main__":
    main()
