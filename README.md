# LifeMate Voice Agent

[![CI](https://github.com/fisherman611/lifemate-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/fisherman611/lifemate-voice-agent/actions/workflows/ci.yml)

A Vietnamese voice assistant that **gets things done in phone apps**. You speak a request, and it finds the right apps and calls their functions in the right order. It runs on one GPU with no internet connection.

Built by a team for the **Zalo AI Challenge 2026, LifeMate track**.

## Example

The user says:

> *"Nếu mai mưa thì dời lịch chạy bộ một tiếng rồi nhắn giờ mới cho sếp."*
>
> "If it rains tomorrow, move my run by an hour and text my boss the new time."

The agent has to work out these steps by itself:

| Step | Function call | Why |
|---|---|---|
| 1 | `weather.get_forecast` | Will it rain tomorrow? |
| 2 | `calendar.list_events` | Find the run |
| 3 | `calendar.update_event` | Move it by one hour |
| 4 | `contacts.search` | Find the boss's number |
| 5 | `sms.send` | Send the new time |

## How it works

There is one agent. It uses three models, and the rest is plain Python.

```mermaid
flowchart LR
    A[Speech] --> B["1. Speech to text"]
    B --> C["2. Find the<br/>relevant apps"]
    C --> D["3. Choose the<br/>next step"]
    D -->|function call| E["4. Check and<br/>run it"]
    E -->|result| D
    D -->|done| F[Finished request]
```

1. **Speech to text.** PhoWhisper-large writes down what the user said. It also sees the earlier turns of the conversation, which helps with names already mentioned.
2. **Find the relevant apps.** Keyword search (BM25) and a small embedding model pick the apps that matter, so the agent does not have to read the full documentation of every app.
3. **Choose the next step.** Qwen3.5-4B, fine-tuned for this task, picks one function and its arguments.
4. **Check and run it.** Python validates the call, runs it and passes the result back. Steps 3 and 4 repeat until the request is finished.

The competition allowed under 6 billion parameters in total. The three models use 5.9 billion.

## The main idea: multiple choice instead of free writing

A small language model that writes function calls freely often invents functions or IDs that do not exist. Here it answers multiple-choice questions, and can only reply with one of the letters offered:

```text
Which function comes next?
A) contacts.search
B) sms.send
Answer: B

Who should receive the message?
A) ct_01 (Lan)
B) ct_07 (Lan Anh)
Answer: A
```

The real prompts are in Vietnamese. The model cannot pick a function that does not exist, and only free text, such as the message itself, is written word by word.

## Try it

The tests need no GPU, models or competition data:

```bash
pip install -e ".[dev]"
pytest
```

<details>
<summary><b>Run the full agent, score it, or train the models</b></summary>

### Run the agent

You need Linux, an NVIDIA GPU with 24 GB or more, and the competition data.

```bash
bash docker/download_models.sh        # needs the Hugging Face CLI
docker build -f docker/Dockerfile -t lifemate .
docker run --rm --gpus all --network none \
  -v "$PWD/data:/data:ro" -v "$PWD/result:/result" lifemate
```

`/data` must hold one split folder, such as `public_test/`. The output is `submission.jsonl` plus a `trace.jsonl` for debugging.

### Score predictions on labelled data

```bash
python -m lifemate.metrics prepare-gold --data-root data --output gold.jsonl
python -m lifemate.metrics score --gold gold.jsonl --submission result/submission.jsonl \
  --catalog data/train/train_tools_catalog.json --replay --data-root data
```

### Train the models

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

</details>

## Where to look in the code

| Start here | What it does |
|---|---|
| [`agent.py`](src/lifemate/agent.py) | The main loop: choose, check, run, repeat |
| [`decisions.py`](src/lifemate/decisions.py) | The multiple-choice questions, shared by training and inference |
| [`retrieval.py`](src/lifemate/retrieval.py) | Finding the relevant apps |
| [`asr.py`](src/lifemate/asr.py) | Speech to text |
| [`pipeline.py`](src/lifemate/pipeline.py) | One request from audio to result |
| [`metrics/`](src/lifemate/metrics) | Local version of the competition score |
| [`training/`](training) | Fine-tuning for all three models |
| [`tests/`](tests) | Tests, run by CI on every change to `main` |

## Data and license

The competition data may not be redistributed, so this repository has none of it. The code is under the [MIT license](LICENSE). The base models keep their own licenses: [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-large), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [vietnamese-bi-encoder](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder).
