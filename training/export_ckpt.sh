#!/bin/bash
# verl FSDP checkpoint -> Hugging Face model folder that vLLM can serve.
#   training/export_ckpt.sh <run>/checkpoints/global_step_N <out dir>
set -eo pipefail
STEP_DIR=$1; OUT=$2
python -m verl.model_merger merge --backend fsdp --local_dir "$STEP_DIR/actor" --target_dir "$OUT"
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json; do
    [ -e "$OUT/$f" ] || [ ! -e "$STEP_DIR/actor/huggingface/$f" ] || cp "$STEP_DIR/actor/huggingface/$f" "$OUT/"
done
