#!/bin/bash
# Launch single-base multi-LoRA verified A/B inference server on Zhixingyun RTX 4090
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/vla_runs}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PORT="${PORT:-6030}"

export HF_HOME="${DATA_ROOT}/.cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

exec "${PYTHON_BIN}" -u serving/multi_lora_ab_server.py \
  --host 0.0.0.0 --port "${PORT}" \
  --slot "v0=${DATA_ROOT}/outputs/so101_raw_v0/model/checkpoints/021505/pretrained_model|${DATA_ROOT}/outputs/so101_raw_v0/dataset|local/so101_raw_v0" \
  --slot "v3=${DATA_ROOT}/outputs/so101_clean_v3/model/checkpoints/024395/pretrained_model|${DATA_ROOT}/outputs/so101_clean_v3/dataset|local/so101_clean_v3" \
  --default v3
