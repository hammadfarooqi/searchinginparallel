#!/bin/bash
# Test both agents on HotpotQA, 2Wiki and MuSiQue: temperature 1.0, 4 samples per question.
#   MODELS="cap3=3=$RUNS/cap3/best cap1=1=$RUNS/cap1/best base3=3=Qwen/Qwen2.5-3B-Instruct" sbatch eval/eval.slurm
#SBATCH --job-name=eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
set -eo pipefail
DATA=${DATA:?set DATA to the corpus root}; OUT=${OUT:?set OUT to the output dir}
RETRIEVAL_PY=${RETRIEVAL_PY:?set RETRIEVAL_PY to the retrieval env python}
CODE=${CODE:-$SLURM_SUBMIT_DIR}
[ -f "$CODE/training/train.slurm" ] || { echo "submit from the repository root"; exit 1; }
export PYTHONPATH=$CODE:${PYTHONPATH:-} PYTHONUNBUFFERED=1
cd "$CODE"; mkdir -p "$OUT"
IFS=, read -r G0 G1 <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
[ -n "${MODELS:-}" ] || { echo "set MODELS"; exit 1; }
R=; V=
trap 'kill $R $V 2>/dev/null' EXIT
wait_url() { until curl -sf "$1" >/dev/null; do kill -0 $2 || return 1; sleep 5; done; }

for d in hotpotqa 2wiki musique; do
    C=$DATA/$d/validation
    CUDA_VISIBLE_DEVICES=$G1 OMP_NUM_THREADS=8 "$RETRIEVAL_PY" server/retrieval_server.py --port 8000 \
        --corpus-dir "$C" --dense-device cuda > "$OUT/server-$d.log" 2>&1 &
    R=$!; wait_url http://127.0.0.1:8000/health $R || { echo "retrieval server failed on $d"; tail -20 "$OUT/server-$d.log"; exit 1; }
    for m in $MODELS; do
        name=${m%%=*}; rest=${m#*=}; cap=${rest%%=*}; path=${rest#*=}
        CUDA_VISIBLE_DEVICES=$G0 vllm serve "$path" --port 8100 --generation-config vllm --max-model-len 8192 \
            --gpu-memory-utilization 0.85 --dtype bfloat16 > "$OUT/vllm.log" 2>&1 &
        V=$!; wait_url http://127.0.0.1:8100/v1/models $V || { echo "vLLM failed for $name"; tail -20 "$OUT/vllm.log"; exit 1; }
        python eval/run_eval.py --corpus-dir "$C" --qids eval/qids/$d.txt --cap $cap --out "$OUT/$name-$d.jsonl"
        kill $V; wait $V || true; V=; sleep 15
    done
    kill $R; wait $R || true; R=; sleep 15
done
