# LifeMate Voice Agent

[![CI](https://github.com/fisherman611/lifemate-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/fisherman611/lifemate-voice-agent/actions/workflows/ci.yml)

An offline Vietnamese voice agent. It listens to a spoken request, works out which phone apps are involved, and carries the request out through tool calls:

> *"Nếu mai mưa thì dời lịch chạy bộ một tiếng rồi nhắn giờ mới cho sếp."*
> (If it rains tomorrow, move my run by an hour and text my boss the new time.)
>
> `weather.get_forecast` → `calendar.list_events` → `calendar.update_event` → `contacts.search` → `sms.send`

Team project for the **Zalo AI Challenge 2026, LifeMate track**. The rules shaped the design: under 6B parameters in total, one GPU, no network, and 30 seconds per request including speech recognition.

## How it works

One agent and three models. Everything around the models is plain Python.

```mermaid
flowchart LR
    A[Speech] --> B["ASR<br/>PhoWhisper-large, 1.54B"]
    B --> C["App retrieval<br/>BM25 + bi-encoder, 0.14B"]
    C --> D["Next decision<br/>Qwen3.5-4B, 4.21B"]
    D -->|tool call| E["Validate and execute"]
    E -->|result| D
    D -->|stop| F[Calls + final app state]
```

**1. Speech recognition with context.** The recogniser is prompted with the earlier turns of the conversation, which helps with names that were already mentioned.

**2. Two-tier tool catalog.** Retrieval picks the relevant apps and gives them full schemas. The other apps are still listed by tool name, so a retrieval miss makes a tool harder to use, not impossible.

**3. Tool calls as single-token decisions.** A 4B model writing free-form JSON invents tools and ids. Here each step is a short series of multiple-choice questions, and vLLM may only answer with one of the offered labels:

```text
[Q1] Bước tiếp theo là gì?                   which tool next?
A) contacts.search – Tìm người trong danh bạ
B) sms.send – Gửi tin nhắn
...
Đáp án: B
[Q2] sms.send: contact_id = ?                ids come from earlier tool results only
A) ct_01 (Lan, 0901...)
B) ct_07 (Lan Anh, 0912...)
Đáp án: A
```

Tool names, enum values and argument names are valid by construction. Only free text, such as the message body, is generated.

**4. Same code for training and inference.** [`run_step`](src/lifemate/decisions.py) builds the prompt in both cases, driven by the labels or by the model, so the two formats cannot drift apart.

**5. Recovery.** An empty search is retried without its text filter, because the recogniser has often misheard the query. When time runs out, the calls already made are returned.

## Results

The competition score (0-100) gives a request points only if the final state of every app is exactly right, then scales them by tool-call F1.

| Public leaderboard, 634 requests | Score |
|---|---:|
| PhoWhisper-medium recogniser | 59 |
| + PhoWhisper-large with conversation prompts | 62.04 |
| + retry of empty searches | **62.76** |

This repository contains the 62.76 configuration.

| Tool model, 128 held-out requests | Score |
|---|---:|
| Qwen3.5-4B, no fine-tuning, writes tool calls freely | 39.1 |
| Fine-tuned on decisions, perfect transcripts | **76.5** |
| Fine-tuned on decisions, transcripts with ASR errors | 63.5 |

Speech errors cost about 13 points. The gain over the first row combines fine-tuning and the decision format; we did not measure them separately.

| PhoWhisper-large fine-tuning, 405 held-out utterances | WER |
|---|---:|
| LoRA, cross-entropy | 7.6% |
| + label smoothing | 7.0% |
| + auxiliary CTC loss | 6.6% |
| + conversation prompt | **6.2%** |

Differences under about 1.5 points are within run-to-run noise.

| Retrieval: all needed apps kept | Seen apps (109) | Unseen apps (259) |
|---|---:|---:|
| Bi-encoder top 5, before fine-tuning | 82.6% | 78.4% |
| Bi-encoder top 5, fine-tuned | 92.7% | 86.9% |
| + BM25 top 4 | **97.2%** | **98.1%** |

The hybrid keeps 6.5 to 6.9 of about 9 installed apps. The BM25 synonyms were written by people who knew the unseen apps, so that last number is optimistic.

**Latency:** 3.7 s per request on average and 8.0 s at worst, speech included, over 40 requests on one L40S. This was measured before the code was refactored, with a later checkpoint of the same architecture.

## Project layout

```text
src/lifemate/
  asr.py           speech recognition with conversation prompts
  retrieval.py     BM25 + embedding app retrieval
  catalog.py       tool schemas and the two-tier catalog
  conversation.py  system prompt and message history
  decisions.py     one agent step as single-token questions
  agent.py         decide, validate, execute, repeat
  llm.py           vLLM client and server process
  pipeline.py      the full path for one request
  metrics/         local version of the competition score, with replay
training/          data building and fine-tuning for the three models
docker/            offline image
tests/             run without a GPU, models or competition data
```

## Usage

Run the tests:

```bash
pip install -e ".[dev]"
pytest
```

Run the agent (Linux, an NVIDIA GPU with 24 GB or more, and the competition data):

```bash
bash docker/download_models.sh        # needs the Hugging Face CLI
docker build -f docker/Dockerfile -t lifemate .
docker run --rm --gpus all --network none \
  -v "$PWD/data:/data:ro" -v "$PWD/result:/result" lifemate
```

`/data` must hold one split folder, such as `public_test/`. The output is `submission.jsonl` plus a `trace.jsonl` for debugging.

Score predictions on labelled data:

```bash
python -m lifemate.metrics prepare-gold --data-root data --output gold.jsonl
python -m lifemate.metrics score --gold gold.jsonl --submission result/submission.jsonl \
  --catalog data/train/train_tools_catalog.json --replay --data-root data
```

Train the models:

```bash
pip install -e ".[training]"
python training/train_asr.py --data data --output saved_models/asr
python training/train_retriever.py --data data --output saved_models/retriever
python training/export_tool_model.py strip --output models/qwen-text
python training/build_tool_data.py --data data --retriever saved_models/retriever --output data/tool_model
python training/train_tool_model.py --model models/qwen-text --data data/tool_model --output runs/tool_model
python training/export_tool_model.py merge --base models/qwen-text \
  --adapter runs/tool_model/epoch2 --output saved_models/llm
```

These scripts cover the core recipe. The released checkpoints also used synthetic data (simulated ASR errors, renamed apps) that is not included here, so retraining will not reproduce them exactly.

## Data and license

The competition data may not be redistributed, so this repository has none of it. The code is under the [MIT license](LICENSE). The base models keep their own licenses: [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-large), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [vietnamese-bi-encoder](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder).
