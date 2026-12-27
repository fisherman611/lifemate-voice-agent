"""App retrieval: decide which installed apps get their full schema in the prompt.

Hybrid and recall-oriented: top-k BM25 ∪ top-k embedding ∪ apps already used in the conversation ∪ apps whose ids are
referenced by the kept ones (sending an SMS needs contacts).
"""

from __future__ import annotations

import json
import math
import re
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path

from .catalog import app_of, installed_apps, properties
from .config import RetrievalConfig
from .conversation import request_text, user_text

Encoder = Callable[[Sequence[str]], "Sequence[Sequence[float]]"]


def load_keywords() -> dict[str, list[str]]:
    """Hand-written Vietnamese synonyms per app."""
    return json.loads((resources.files(__package__) / "resources" / "app_keywords.json").read_text(encoding="utf-8"))


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    """Syllables, their accent-free forms (ASR often gets tones wrong) and syllable bigrams (most words)."""
    syllables = re.findall(r"\w+", unicodedata.normalize("NFC", text.lower()))
    plain = [p for s in syllables if (p := strip_accents(s)) != s]
    return syllables + plain + [f"{a}_{b}" for a, b in zip(syllables, syllables[1:])]


def describe_apps(apps: list[dict], keywords: dict[str, list[str]]) -> tuple[dict[str, str], dict[str, set[str]]]:
    """One searchable document per app, and the other apps its parameters take ids from."""
    documents, dependencies = {}, {}
    for app in apps:
        if app["id"] == "sys":
            continue
        name = app.get("name_vi", "")
        parts = [name, name, app.get("description", ""), *keywords.get(app["id"], [])]
        referenced = set()
        for tool in app["tools"]:
            parts += [tool["name"].split(".")[-1].replace("_", " "), tool.get("description", "")]
            for param, schema in properties(tool).items():
                parts += [param.replace("_", " "), schema.get("description", ""), *map(str, schema.get("enum", []))]
                if "x-ref" in schema:
                    referenced.add(schema["x-ref"].split(".")[0])
        documents[app["id"]] = " ".join(p for p in parts if p)
        dependencies[app["id"]] = referenced - {app["id"]}
    return documents, dependencies


class BM25:
    """Okapi BM25 with all term weights computed up front."""

    def __init__(self, documents: dict[str, str], k1: float = 1.2, b: float = 0.75):
        counts = {name: Counter(tokenize(text)) for name, text in documents.items()}
        lengths = {name: sum(c.values()) for name, c in counts.items()}
        average = sum(lengths.values()) / max(1, len(counts))
        frequency = Counter(term for c in counts.values() for term in c)
        idf = {t: math.log(1 + (len(counts) - n + 0.5) / (n + 0.5)) for t, n in frequency.items()}
        self._weights = {
            name: {
                term: idf[term] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[name] / average))
                for term, tf in c.items()
            }
            for name, c in counts.items()
        }

    def score(self, terms: set[str], name: str) -> float:
        weights = self._weights.get(name, {})
        return math.fsum(weights.get(term, 0.0) for term in terms)


def load_encoder(model_dir: str | Path, device: str = "cpu") -> Encoder:
    """Fine-tuned `vietnamese-bi-encoder`; PhoBERT-based, so words must be segmented first."""
    from pyvi import ViTokenizer
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_dir), device=device)
    model.max_seq_length = min(model.max_seq_length or 256, 256)  # PhoBERT has 258 positions
    lock = threading.Lock()

    def encode(texts: Sequence[str]):
        segmented = [ViTokenizer.tokenize(t) for t in texts]
        with lock:
            return model.encode(segmented, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    return encode


def query_of(sample: dict, transcripts: dict[str, str] | None = None) -> str:
    """The request plus the previous user turn, which resolves follow-ups such as "book the second one"."""
    query = request_text(sample, transcripts)
    previous = [t for t in sample.get("history", []) if t["role"] == "user"]
    return f"{query} {user_text(previous[-1], transcripts)}" if previous else query


class AppRetriever:
    def __init__(
        self,
        apps: list[dict],
        encoder: Encoder | None = None,
        config: RetrievalConfig = RetrievalConfig(),
        keywords: dict[str, list[str]] | None = None,
    ):
        documents, self._dependencies = describe_apps(apps, load_keywords() if keywords is None else keywords)
        self._config = config
        self._bm25 = BM25(documents)
        self._encoder = encoder
        self._vectors = dict(zip(documents, encoder(list(documents.values())))) if encoder else {}

    def select(self, sample: dict, transcripts: dict[str, str] | None = None) -> set[str]:
        """Installed apps worth describing in full for this request."""
        candidates = installed_apps(sample)
        query = query_of(sample, transcripts)

        terms = set(tokenize(query))
        lexical = {a: self._bm25.score(terms, a) for a in candidates}
        keep = set(sorted(candidates, key=lambda a: -lexical[a])[: self._config.top_k_bm25])
        if self._encoder:
            vector = self._encoder([query])[0]
            semantic = {a: float(vector @ self._vectors[a]) if a in self._vectors else 0.0 for a in candidates}
            keep |= set(sorted(candidates, key=lambda a: -semantic[a])[: self._config.top_k_embedding])

        installed = set(candidates)
        for turn in sample.get("history", []):
            keep |= {app_of(c["name"]) for c in turn.get("tool_calls") or []} & installed
        for _ in range(2):  # references of references
            keep |= {d for a in keep for d in self._dependencies.get(a, ())} & installed
        return keep
