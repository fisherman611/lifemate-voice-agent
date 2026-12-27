"""Run the pipeline over a split and write `submission.jsonl`.

python -m lifemate.predict --data /data --output /result
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from dataclasses import asdict
from pathlib import Path

from .config import PipelineConfig
from .pipeline import Pipeline, find_split, load_samples, seed_everything

log = logging.getLogger("lifemate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("/data"), help="directory containing the split")
    parser.add_argument("--output", type=Path, default=Path("/result"))
    parser.add_argument("--limit", type=int, help="only the first N samples")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    config = PipelineConfig.from_env()
    seed_everything(config.seed)
    split = find_split(args.data)
    samples = load_samples(split)[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    log.info("%s: %d samples", split.name, len(samples))

    times: list[int] = []
    with (
        Pipeline(split, config) as pipeline,
        open(args.output / "submission.jsonl", "w", encoding="utf-8") as submission,
        open(args.output / "trace.jsonl", "w", encoding="utf-8") as trace,
    ):
        for sample in samples:
            prediction = pipeline.predict(sample)
            times.append(prediction.milliseconds)
            row = {
                "id": prediction.sample_id,
                "tool_calls": prediction.agent.tool_calls,
                "state_hash": prediction.agent.state_hash,
                "time": prediction.milliseconds,
            }
            for file, record in ((submission, row), (trace, asdict(prediction))):
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()
            if len(times) % 20 == 0 or len(times) == len(samples):
                log.info("%d/%d, mean %.0f ms, max %d ms", len(times), len(samples), statistics.mean(times), max(times))


if __name__ == "__main__":
    main()
