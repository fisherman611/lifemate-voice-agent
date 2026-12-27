#!/usr/bin/env bash
# Download the fine-tuned models, pinned by commit. Needed at build time only; inference runs offline.
set -euo pipefail
target=${1:-saved_models}

fetch() { # repo revision directory [extra hf arguments]
  hf download "$1" --revision "$2" --local-dir "$target/$3" "${@:4}"
}

fetch fisherman611/pw-tmp-e46f 85081b30df5a9de0b792aa82a7af7876da74a253 asr
fetch fisherman611/q-f48e 0cd1ed0dd6aaaf3c31cc3dba1b2468ab29a6b071 llm
fetch fisherman611/vibi-appfilter-v2-b 386ba3baf57876a556d06bb5a0eb3a05fa7944ec retriever
fetch Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a tokenizer \
  --include "tokenizer*" "vocab*" "merges*" "chat_template*"
