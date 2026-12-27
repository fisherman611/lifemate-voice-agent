# Self-contained offline image. Build from the repository root after docker/download_models.sh:
#   docker build -f docker/Dockerfile -t lifemate .
#   docker run --rm --gpus all --network none -v <data>:/data:ro -v <out>:/result lifemate
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libsndfile1 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir uv

# vLLM pins its own torch / transformers, so it gets a separate environment.
COPY docker/requirements-vllm.txt /tmp/
RUN uv venv --python 3.12 /opt/vllm \
    && VIRTUAL_ENV=/opt/vllm uv pip install --no-cache --no-deps -r /tmp/requirements-vllm.txt \
         --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match

COPY saved_models /models
COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
RUN uv venv --python 3.10 /opt/app \
    && VIRTUAL_ENV=/opt/app uv pip install --no-cache "/app[inference]"

ENV MODELS_DIR=/models VLLM_BIN=/opt/vllm/bin/vllm
CMD ["/opt/app/bin/python", "-m", "lifemate.predict", "--data", "/data", "--output", "/result"]
