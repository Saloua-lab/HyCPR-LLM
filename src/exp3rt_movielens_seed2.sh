#!/bin/sh
# 2026-12-13: second training run of the adapted EXP3RT student on MovieLens-1M, same Qwen2.5-32B
# teacher annotations (symlinked from exp3rt/MovieLens), seed 426 instead of 425, to separate run-to-run variability
# from the teacher effect (exp3rt_movielens_teacher2.sh). Outputs: exp3rt/MovieLens_S2/student,
# probs/exp3rt_MovieLens_S2-H{,_val}.json. GPU from CUDA_VISIBLE_DEVICES. Skip-if-done.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE"); cd "$HERE"
export HF_HOME="$ROOT/.hf_cache" VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_HOME="$ROOT/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13"
VLLM_PATH="$CUDA_HOME/bin:$PATH"; PY="$ROOT/.venv/bin/python"; VPY="$ROOT/.venv-vllm/bin/python"
N=MovieLens_S2; D="exp3rt/$N"; SRC="exp3rt/MovieLens"
say() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$D"
for f in "$SRC"/*; do b=$(basename "$f"); [ "$b" = student ] && continue; [ -e "$D/$b" ] || ln -s "$(cd "$SRC" && pwd)/$b" "$D/$b"; done
if [ ! -f "$D/student/train_log.json" ]; then
    say "$N: train (seed 426)"; $PY -u exp3rt_train.py "$N" --seed 426 >> "logs/exp3rt_train_$N.log" 2>&1
fi
if [ ! -f "probs/exp3rt_$N-H.json" ]; then
    say "$N: infer"; PATH="$VLLM_PATH" $VPY -u exp3rt_infer.py "$N" >> "logs/exp3rt_infer_$N.log" 2>&1
fi
say "$N: done"
