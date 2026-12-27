"""Fine-tune the app encoder with a multi-positive contrastive loss.

python training/train_retriever.py --data data --output saved_models/retriever

Negatives are the other apps installed on the same phone. Apps of the out-of-domain validation split never appear in
training, not even as negatives. Reports how often every needed app is kept, with and without BM25.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from build_tool_data import past_turns
from pyvi import ViTokenizer
from sentence_transformers import SentenceTransformer
from splits import gold_apps, load_splits

from lifemate.catalog import installed_apps, load_apps
from lifemate.config import RetrievalConfig
from lifemate.retrieval import AppRetriever, describe_apps, load_encoder, load_keywords, query_of

BASE_MODEL = "bkai-foundation-models/vietnamese-bi-encoder"


def recall(retriever: AppRetriever, samples: list[dict]) -> tuple[float, float]:
    """(share of samples whose needed apps are all kept, average number of apps kept)."""
    kept = [retriever.select(s) for s in samples]
    needed = [(gold_apps(s) - {"sys"}, k) for s, k in zip(samples, kept)]
    hits = [gold <= k for gold, k in needed if gold]
    return sum(hits) / len(hits), sum(map(len, kept)) / len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--scale", type=float, default=20.0, help="inverse temperature")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    splits = load_splits(args.data)
    apps = load_apps(args.data / "train" / "train_tools_catalog.json")
    documents, _ = describe_apps(apps, load_keywords())

    examples = []
    for sample in (s for original in splits.train for s in (original, *past_turns(original))):
        candidates = [a for a in installed_apps(sample) if a not in splits.held_out_apps]
        positives = gold_apps(sample) - {"sys"}
        if positives and positives <= set(candidates):
            examples.append((query_of(sample), candidates, positives))
    print(f"{len(examples)} training queries")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(BASE_MODEL, device=device)
    model.max_seq_length = min(model.max_seq_length or 256, 256)

    def encode(texts: list[str]) -> torch.Tensor:
        features = model.tokenize([ViTokenizer.tokenize(t) for t in texts])
        features = {k: v.to(device) if hasattr(v, "to") else v for k, v in features.items()}
        return torch.nn.functional.normalize(model(features)["sentence_embedding"], dim=-1)

    steps = args.epochs * math.ceil(len(examples) / args.batch_size)
    warmup = max(1, steps // 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (steps - s) / steps)
    )
    model.train()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(examples)
        total = 0.0
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start : start + args.batch_size]
            names = sorted({a for _, candidates, _ in batch for a in candidates})
            similarity = args.scale * encode([q for q, _, _ in batch]) @ encode([documents[a] for a in names]).T
            losses = []
            for row, (_, candidates, positives) in zip(similarity, batch):
                everything = row[[names.index(a) for a in candidates]]
                matching = row[[names.index(a) for a in positives]]
                losses.append(everything.logsumexp(0) - matching.logsumexp(0))
            loss = torch.stack(losses).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)
        print(f"epoch {epoch}: loss {total / len(examples):.4f}", flush=True)
    model.eval()
    model.save(str(args.output))

    encoder = load_encoder(args.output, device)
    for name, config in (("embedding", RetrievalConfig(top_k_bm25=0)), ("hybrid", RetrievalConfig())):
        retriever = AppRetriever(apps, encoder, config)
        for split, samples in (("val_in", splits.val_in), ("val_ood", splits.val_ood)):
            hit_rate, size = recall(retriever, samples)
            print(f"{name:9} {split:7} recall {hit_rate:.1%} with {size:.1f} apps kept")


if __name__ == "__main__":
    main()
