"""Speech recognition with a fine-tuned PhoWhisper-large, prompted with the conversation so far."""

from __future__ import annotations

import logging
from pathlib import Path

from .conversation import audio_id

log = logging.getLogger(__name__)
SAMPLE_RATE = 16_000
START_OF_PREVIOUS = "<|startofprev|>"
MAX_PROMPT_TOKENS = 180


def utterances(sample: dict) -> list[dict]:
    """Every user utterance in order, final request last, each with the turns that precede it.

    `context` holds ("text", str) for turns known as text and ("audio", id) for turns that must come from the ASR.
    """
    found, context = [], []
    for turn in sample["history"]:
        if turn["role"] == "user" and turn.get("audio"):
            uid = audio_id(turn["audio"])
            found.append({"id": uid, "audio": turn["audio"], "context": list(context), "text": turn.get("audio_text")})
            context.append(("audio", uid))
        elif text := turn.get("audio_text" if turn["role"] == "user" else "text"):
            context.append(("text", text))
    found.append({"id": sample["id"], "audio": sample["audio"], "context": context, "text": sample.get("audio_text")})
    return found


def context_text(context: list[tuple[str, str]], transcripts: dict[str, str]) -> str:
    parts = [transcripts.get(value, "") if kind == "audio" else value for kind, value in context]
    return " ".join(p.strip() for p in parts if p.strip())


def prompt_ids(tokenizer, text: str) -> list[int]:
    """Whisper previous-text prompt, keeping the most recent tokens."""
    if not text:
        return []
    ids = tokenizer(" " + text, add_special_tokens=False).input_ids[-MAX_PROMPT_TOKENS:]
    return [tokenizer.convert_tokens_to_ids(START_OF_PREVIOUS), *ids]


def read_wav(path: Path):
    import soundfile

    audio, rate = soundfile.read(path, dtype="float32")
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {rate}")
    return audio.mean(axis=1) if audio.ndim > 1 else audio


class SpeechRecognizer:
    def __init__(self, model_dir: str | Path, device: str = "cuda", beams: int = 5):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._torch, self._device, self._beams = torch, device, beams
        self._dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self._processor = WhisperProcessor.from_pretrained(model_dir)
        model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=self._dtype)
        self._model = model.to(device).eval()

    def transcribe(self, audio, previous_text: str = "") -> str:
        torch = self._torch
        features = self._processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        prompt = prompt_ids(self._processor.tokenizer, previous_text)
        extra = {"prompt_ids": torch.tensor(prompt, device=self._device)} if prompt else {}
        with torch.inference_mode():
            ids = self._model.generate(
                input_features=features.input_features.to(self._device, dtype=self._dtype),
                language="vi",
                task="transcribe",
                num_beams=self._beams,
                max_new_tokens=200,
                **extra,
            )[0].tolist()
        start = self._model.config.decoder_start_token_id
        if start in ids:  # generate() echoes the prompt
            ids = ids[ids.index(start) :]
        return self._processor.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def transcribe_sample(self, sample: dict, split_dir: Path) -> dict[str, str]:
        """{utterance id: transcript}; each transcript becomes context for the following utterances."""
        transcripts: dict[str, str] = {}
        for item in utterances(sample):
            try:
                audio = read_wav(split_dir / item["audio"])
                transcripts[item["id"]] = self.transcribe(audio, context_text(item["context"], transcripts))
            except Exception:  # an unreadable clip should not lose the rest of the conversation
                log.exception("ASR failed on %s", item["id"])
                transcripts[item["id"]] = ""
        return transcripts
