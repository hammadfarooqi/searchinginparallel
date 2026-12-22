#!/bin/bash
# GRPO training on one node with 8 GPUs. Two retrieval servers (HotpotQA, 2Wiki) share the last two GPUs.
#   CAP=3 RUN=cap3 sbatch training/train.slurm     # parallel agent
#   CAP=1 RUN=cap1 sbatch training/train.slurm     # sequential agent
# Resubmit with the same RUN to resume.
#SBATCH --job-name=grpo
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=7-00:00:00
set -eo pipefail

CAP=${CAP:-3}; RUN=${RUN:-cap$CAP}; STEPS=${STEPS:-600}; SEED=42
N_GPUS=${N_GPUS:-8}; PORT=8000; PORT2=8001
DATA=${DATA:?set DATA to the corpus root}; RUNS=${RUNS:?set RUNS to the output root}
RETRIEVAL_PY=${RETRIEVAL_PY:?set RETRIEVAL_PY to the retrieval env python}
CODE=${CODE:-$SLURM_SUBMIT_DIR}
[ -f "$CODE/training/train.slurm" ] || { echo "submit from the repository root"; exit 1; }
OUT=$RUNS/$RUN; CKPT=$OUT/checkpoints
mkdir -p "$OUT"
[ "$(cat "$CKPT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)" -lt "$STEPS" ] || { echo "$RUN already done"; exit 0; }
export PYTHONPATH=$CODE:${PYTHONPATH:-} PYTHONUNBUFFERED=1 WANDB_MODE=offline
cd "$CODE"

CUDA_VISIBLE_DEVICES=$((N_GPUS - 1)) OMP_NUM_THREADS=8 "$RETRIEVAL_PY" server/retrieval_server.py --port $PORT \
    --corpus-dir "$DATA/hotpotqa/train" --dense-device cuda --dense-dtype float16 > "$OUT/server-hotpotqa.log" 2>&1 &
S1=$!
CUDA_VISIBLE_DEVICES=$((N_GPUS - 2)) OMP_NUM_THREADS=8 "$RETRIEVAL_PY" server/retrieval_server.py --port $PORT2 \
    --corpus-dir "$DATA/2wiki/train" --dense-device cuda --dense-dtype float16 > "$OUT/server-2wiki.log" 2>&1 &
S2=$!
BEST_PID=
trap 'kill $S1 $S2 $BEST_PID 2>/dev/null' EXIT
for spec in $PORT:hotpotqa $PORT2:2wiki; do
    p=${spec%%:*}; d=${spec##*:}
    until curl -sf http://127.0.0.1:$p/health >/dev/null; do
        kill -0 $S1 && kill -0 $S2 || { echo "retrieval server died"; exit 1; }
        sleep 10
    done
    want=$(python -c "import json;print(json.load(open('$DATA/$d/train/stats.json'))['n_sentences'])")
    got=$(curl -sf http://127.0.0.1:$p/health | python -c "import json,sys;print(json.load(sys.stdin)['n_sentences'])")
    [ "$got" = "$want" ] || { echo "port $p serves another corpus"; exit 1; }
done

python training/write_tool_config.py --port $PORT --out "$OUT/tools.yaml"
python training/prep_data.py --hotpot-dir "$DATA/hotpotqa/train" --wiki-dir "$DATA/2wiki/train" \
    --wiki-test-dir "$DATA/2wiki/validation" --cap "$CAP" --seed $SEED \
    --hotpot-url http://127.0.0.1:$PORT --wiki-url http://127.0.0.1:$PORT2 --out-dir "$OUT/data"

ARGS=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=false
    data.train_files="$OUT/data/train.parquet" data.val_files="$OUT/data/val.parquet"
    data.train_batch_size=64 data.max_prompt_length=2048 data.max_response_length=6144
    data.filter_overlong_prompts=true data.return_raw_chat=true
    data.seed=$SEED data.shuffle=false
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    actor_rollout_ref.model.use_remove_padding=false
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=64
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=1e-4
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0.0021 actor_rollout_ref.actor.clip_ratio=0.2
    actor_rollout_ref.actor.entropy_checkpointing=true
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
    actor_rollout_ref.actor.fsdp_config.param_offload=true
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.do_sample=true actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 actor_rollout_ref.rollout.val_kwargs.top_k=-1
    actor_rollout_ref.rollout.val_kwargs.n=4
    actor_rollout_ref.rollout.enforce_eager=true
    actor_rollout_ref.rollout.max_model_len=8192
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.multi_turn.enable=true
    actor_rollout_ref.rollout.multi_turn.format=hermes
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=10
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls="$CAP"
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=5000
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$OUT/tools.yaml"
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$CODE/training/agent_loop.yaml"
    actor_rollout_ref.rollout.agent.default_agent_loop=grasp_tool_agent
    actor_rollout_ref.rollout.agent.num_workers=8
    reward.custom_reward_function.path="$CODE/reward/verl_entry.py"
    reward.custom_reward_function.name=compute_score
    reward.reward_model.enable=false
    trainer.n_gpus_per_node=$N_GPUS trainer.nnodes=1
    trainer.total_training_steps=$STEPS trainer.save_freq=20 trainer.test_freq=20
    trainer.max_actor_ckpt_to_keep=1 trainer.resume_mode=auto
    trainer.val_before_train=true
    trainer.logger='[console]' trainer.project_name=searchinginparallel trainer.experiment_name="$RUN"
    trainer.default_local_dir="$CKPT"
    trainer.rollout_data_dir="$OUT/rollouts"
    hydra.run.dir="$OUT/hydra"
    ray_kwargs.ray_init.num_cpus=64
    +ray_kwargs.ray_init.include_dashboard=false
)

rm -f "$OUT/best_export.stop"
python training/best_export.py "$OUT" --loop >> "$OUT/best-export.log" 2>&1 &
BEST_PID=$!
python -m verl.trainer.main_ppo "${ARGS[@]}" 2>&1 | tee -a "$OUT/train.log" || true
touch "$OUT/best_export.stop"
wait $BEST_PID || true
BEST_PID=
python training/best_export.py "$OUT" >> "$OUT/best-export.log" 2>&1 || true
