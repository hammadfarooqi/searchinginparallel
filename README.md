# Searching in Parallel

Code for training Qwen2.5-3B-Instruct with GRPO as a search agent that can call up to three tools in one turn, and for comparing it with the same agent limited to one call per turn. The setup rebuilds [GRASP](https://arxiv.org/abs/2607.10463) and changes its reward:

```
R = R_A + 0.7 R_R + 0.15 R_S + 0.5 R_E + 0.0375 R_P
```

`R_A` is answer F1. `R_R` is F1 of the paragraphs read against the gold paragraphs. `R_S` is the share of searches that found new gold paragraphs, times the share of gold paragraphs found. `R_E` pays for unused turns, and `R_P` pays for unused tool calls. `R_E` and `R_P` are paid only when `R_A > 0.5`.

## Layout

| Path | What it does |
|---|---|
| `corpus/` | Builds the HotpotQA, 2WikiMultiHopQA and MuSiQue corpora and their indexes |
| `index/` | BM25 index (keyword search) and Qwen3-Embedding-0.6B index (semantic search), over sentences |
| `server/` | FastAPI retrieval server: `semantic_search`, `keyword_search`, `read_chunk` |
| `agent/` | Prompt, tool schemas, turn rules with the tolerant tool-call parser, and the evaluation loop |
| `reward/` | The reward function, and the entry point that verl calls |
| `tools/` | The retrieval client and the verl tool wrapper |
| `training/` | verl agent loop, training data, GRPO job, best-checkpoint export |
| `eval/` | Test runner, metrics, test question lists |

## Environments

Two Python 3.11 environments. They talk only over HTTP.

- `requirements-retrieval.txt`: corpus, indexes, retrieval server.
- `requirements-verl.txt`: verl 0.9.1 with vLLM 0.24.0, for training and evaluation.

## Reproduce

Set `DATA` to a folder for the corpora, `RUNS` to a folder for the training runs, and `RETRIEVAL_PY` to the Python of the retrieval environment.

1. Build the corpora and indexes (retrieval environment, one GPU):
   ```bash
   bash corpus/build_all.sh
   ```
2. Train both agents (verl environment, 8 GPUs per run). Each run keeps its latest checkpoint and a 16-bit copy of the best validation checkpoint in `$RUNS/<run>/best`:
   ```bash
   CAP=3 RUN=cap3 sbatch training/train.slurm
   CAP=1 RUN=cap1 sbatch training/train.slurm
   ```
3. Test both agents on the three test sets (verl environment, 2 GPUs):
   ```bash
   MODELS="cap3=3=$RUNS/cap3/best cap1=1=$RUNS/cap1/best" OUT=<dir> sbatch eval/eval.slurm
   ```

Training uses 600 steps of 64 questions (32 HotpotQA, 32 2Wiki), 4 attempts per question, learning rate 1e-6, KL coefficient 1e-4, entropy bonus 0.0021, temperature 1.0, at most 10 turns, and validation every 20 steps on 256 held-out questions. MuSiQue is used only for testing.
