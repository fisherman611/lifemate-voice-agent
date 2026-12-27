"""LoRA fine-tuning of PhoWhisper-large with conversation context.

python training/train_asr.py --data data --output saved_models/asr

  - the decoder is prompted with the previous turns, dropped 40% of the time so the model never depends on them
  - label smoothing plus an auxiliary CTC head on the encoder (training only) keep the decoder tied to the audio
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jiwer
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from splits import load_splits
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from lifemate.asr import SAMPLE_RATE, context_text, prompt_ids, read_wav, utterances
from lifemate.metrics.asr import normalize_text

BASE_MODEL = ("vinai/PhoWhisper-large", "b9136a44b5f2ca664bd0b8f74baecf1715f6eeeb")
SAMPLES_PER_FRAME, MAX_FRAMES = 320, 1500  # Whisper encoder output


class Utterances(torch.utils.data.Dataset):
    def __init__(self, samples: list[dict], root: Path, processor, prompt_dropout: float):
        self.items = []
        for sample in samples:
            clips = [u for u in utterances(sample) if u["text"]]
            gold = {u["id"]: u["text"] for u in clips}
            self.items += [(root / u["audio"], u["text"], context_text(u["context"], gold)) for u in clips]
        self.processor, self.prompt_dropout = processor, prompt_dropout

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        path, text, context = self.items[index]
        audio, tokenizer = read_wav(path), self.processor.tokenizer
        use_prompt = torch.rand(()).item() >= self.prompt_dropout
        return {
            "features": self.processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE).input_features[0],
            "frames": min(MAX_FRAMES, -(-len(audio) // SAMPLES_PER_FRAME)),
            "prompt": prompt_ids(tokenizer, context) if use_prompt else [],
            "target": tokenizer(text).input_ids,  # <sot> <vi> <transcribe> <notimestamps> text <eot>
        }


class Collator:
    """Decoder input is prompt + target shifted by one; prompt positions carry no loss."""

    def __init__(self, pad_id: int, ctc_ids: dict[int, int]):
        self.pad_id, self.ctc_ids = pad_id, ctc_ids

    def __call__(self, batch: list[dict]) -> dict:
        def pad(rows: list[list[int]], value: int) -> torch.Tensor:
            width = max(map(len, rows))
            return torch.tensor([row + [value] * (width - len(row)) for row in rows])

        ctc = [[self.ctc_ids[t] for t in x["target"] if t in self.ctc_ids] for x in batch]
        return {
            "input_features": torch.stack([torch.as_tensor(x["features"]) for x in batch]),
            "decoder_input_ids": pad([(x["prompt"] + x["target"])[:-1] for x in batch], self.pad_id),
            "labels": pad([[-100] * len(x["prompt"]) + x["target"][1:] for x in batch], -100),
            "prompts": [x["prompt"] for x in batch],
            "ctc_targets": torch.tensor([t for row in ctc for t in row], dtype=torch.long),
            "ctc_target_lengths": torch.tensor([len(row) for row in ctc]),
            "ctc_input_lengths": torch.tensor([x["frames"] for x in batch]),
        }


class ContextTrainer(Seq2SeqTrainer):
    def __init__(self, *args, ctc_weight: float, smoothing: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.ctc_weight, self.smoothing = ctc_weight, smoothing

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """(1 - w) * attention loss + w * CTC loss."""
        outputs = model(
            input_features=inputs["input_features"],
            decoder_input_ids=inputs["decoder_input_ids"],
        )
        attention = F.cross_entropy(
            outputs.logits.float().flatten(0, 1), inputs["labels"].flatten(), label_smoothing=self.smoothing
        )
        head = self.accelerator.unwrap_model(model).ctc_head
        log_probs = head(outputs.encoder_last_hidden_state.to(head.weight.dtype)).float().log_softmax(-1)
        ctc = F.ctc_loss(
            log_probs.transpose(0, 1),
            inputs["ctc_targets"],
            inputs["ctc_input_lengths"],
            inputs["ctc_target_lengths"],
            zero_infinity=True,
        )
        loss = (1 - self.ctc_weight) * attention + self.ctc_weight * ctc
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **_):
        """Decode one clip at a time: Whisper accepts a single prompt per batch."""
        model, rows = self.accelerator.unwrap_model(model), []
        start = model.config.decoder_start_token_id
        for features, prompt in zip(inputs["input_features"], inputs["prompts"]):
            extra = {"prompt_ids": torch.tensor(prompt, device=features.device)} if prompt else {}
            with torch.no_grad(), self.compute_loss_context_manager():
                ids = model.generate(
                    input_features=features[None], language="vi", task="transcribe", max_new_tokens=200, **extra
                )[0].tolist()
            rows.append(ids[ids.index(start) :] if start in ids else ids)
        width = max(map(len, rows))
        pad = self.processing_class.tokenizer.pad_token_id
        predictions = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=inputs["labels"].device)
        return None, predictions, inputs["labels"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--prompt-dropout", type=float, default=0.4)
    args = parser.parse_args()

    processor = WhisperProcessor.from_pretrained(BASE_MODEL[0], revision=BASE_MODEL[1])
    tokenizer = processor.tokenizer
    tokenizer.set_prefix_tokens(language="vi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL[0], revision=BASE_MODEL[1])
    model.generation_config.forced_decoder_ids = None
    targets = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=targets))
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = model.config.mask_feature_prob = 0.05

    splits = load_splits(args.data)
    root = args.data / "train"
    train = Utterances(splits.train + splits.val_ood, root, processor, args.prompt_dropout)
    validation = Utterances(splits.val_in, root, processor, prompt_dropout=0.0)

    # CTC over the tokens that occur in the transcripts (0 is the blank) instead of the full 51k vocabulary.
    used = sorted({t for _, text, _ in train.items for t in tokenizer(text).input_ids if t < tokenizer.eos_token_id})
    ctc_ids = {token: i for i, token in enumerate(used, 1)}
    model.ctc_head = torch.nn.Linear(model.config.d_model, len(used) + 1)

    def word_error_rate(prediction) -> dict[str, float]:
        def decode(ids):
            ids = ids.copy()
            ids[ids == -100] = tokenizer.pad_token_id
            return [normalize_text(t) for t in tokenizer.batch_decode(ids, skip_special_tokens=True)]

        return {"wer": jiwer.wer(decode(prediction.label_ids), decode(prediction.predictions))}

    trainer = ContextTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=f"{args.output}_checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accumulate,
            bf16=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            remove_unused_columns=False,
            label_names=["labels"],
            dataloader_num_workers=4,
            report_to=[],
            seed=42,
        ),
        train_dataset=train,
        eval_dataset=validation,
        data_collator=Collator(tokenizer.pad_token_id, ctc_ids),
        compute_metrics=word_error_rate,
        processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        ctc_weight=args.ctc_weight,
        smoothing=args.label_smoothing,
    )
    trainer.train()
    best = trainer.model
    del best.ctc_head
    best.merge_and_unload().half().save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
