#!/usr/bin/env bash
# Evaluate a checkpoint on a test list: bash scripts/evaluate.sh <checkpoint.pt> <list.jsonl> <output dir>
set -euo pipefail
CKPT=${1:?checkpoint}; LIST=${2:?list}; OUT=${3:?output dir}
NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}
ARGS=(--checkpoint "$CKPT" --list "$LIST" --output "$OUT" --num-shards "$NPROC")
for g in $(seq 0 $((NPROC - 1))); do
  CUDA_VISIBLE_DEVICES=$g python evaluate.py "${ARGS[@]}" --shard "$g" &
done
wait
python evaluate.py "${ARGS[@]}" --merge
