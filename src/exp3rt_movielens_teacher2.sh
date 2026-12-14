#!/bin/sh
# 2026-12-12: teacher-sensitivity check of the adapted EXP3RT on MovieLens-1M: same prep
# (copied from exp3rt/MovieLens), teacher Mistral-Small-24B-Instruct-2501 instead of Qwen2.5-32B-Instruct
# (another model family; Llama-3.3-70B and Gemma-2 are gated for our HF account). Student, training and
# inference unchanged. Outputs: exp3rt/MovieLens_MS24/, probs/exp3rt_MovieLens_MS24-H{,_val}.json.
# One GPU (CUDA_VISIBLE_DEVICES, default 2). Skip-if-done like run_exp3rt.sh, so it can be re-run.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE"); cd "$HERE"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export HF_HOME="$ROOT/.hf_cache" VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_HOME="$ROOT/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13"
VLLM_PATH="$CUDA_HOME/bin:$PATH"; PY="$ROOT/.venv/bin/python"; VPY="$ROOT/.venv-vllm/bin/python"
N=MovieLens_MS24; D="exp3rt/$N"; T=mistralai/Mistral-Small-24B-Instruct-2501
say() { echo "[$(date '+%F %T')] $*"; }
if [ ! -f "$D/teacher.done" ]; then
    say "$N: teacher ($T)"; PATH="$VLLM_PATH" $VPY -u exp3rt_teacher.py "$N" all --model "$T" >> "logs/exp3rt_teacher_$N.log" 2>&1
    touch "$D/teacher.done"
fi
if [ ! -f "$D/student/train_log.json" ]; then
    say "$N: train"; $PY -u exp3rt_train.py "$N" >> "logs/exp3rt_train_$N.log" 2>&1
fi
if [ ! -f "probs/exp3rt_$N-H.json" ]; then
    say "$N: infer"; PATH="$VLLM_PATH" $VPY -u exp3rt_infer.py "$N" >> "logs/exp3rt_infer_$N.log" 2>&1
fi
say "$N: done"
