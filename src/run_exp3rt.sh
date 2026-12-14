#!/bin/sh
# Run the whole EXP3RT baseline (Yelp, then Amazon-Books, then MovieLens-1M with rating-derived preferences) on one GPU, unattended.
# Safe to re-run at any time, e.g. in a new cluster job: every step skips what is already done
# (the teacher resumes record by record, training resumes from its last checkpoint).
#
# Usage:    nohup sh <root>/recomputed/run_exp3rt.sh > <root>/recomputed/logs/exp3rt_run.log 2>&1 &
# Progress: tail -f <root>/recomputed/logs/exp3rt_run.log   (per-step logs: logs/exp3rt_<step>_<Name>.log)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
cd "$HERE"
export HF_HOME="$ROOT/.hf_cache"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# FlashInfer's JIT sampling kernel does not build here (its cccl headers do not match nvcc 13.5): use vLLM's own sampler
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p logs probs

# a new cluster job may lose the venvs' python symlinks; recreate them (installed packages are kept)
[ -x "$ROOT/.venv/bin/python" ] || python3 -m venv "$ROOT/.venv"
[ -x "$ROOT/.venv-vllm/bin/python" ] || python3 -m venv "$ROOT/.venv-vllm"
# ...and the execute bit of the binaries inside them (triton's ptxas-blackwell, nvcc, ...)
for v in "$ROOT/.venv" "$ROOT/.venv-vllm"; do
    find "$v/lib" -path '*/bin/*' -type f ! -perm -u+x ! -name '*.py' ! -name '*.h' -exec chmod u+x {} + 2>/dev/null || true
done
# FlashInfer (inside vLLM) JIT-compiles kernels and needs nvcc: use the CUDA 13 toolkit shipped in .venv-vllm
export CUDA_HOME="$ROOT/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13"
VLLM_PATH="$CUDA_HOME/bin:$PATH"
PY="$ROOT/.venv/bin/python"
VPY="$ROOT/.venv-vllm/bin/python"

say() { echo "[$(date '+%F %T')] $*"; }

# EXP3RT_SETS restricts the run, e.g. EXP3RT_SETS="movielens:MovieLens" (default: all three, in this order)
for pair in ${EXP3RT_SETS:-yelp:YELP amazon:AmazonBooks movielens:MovieLens}; do
    ds=${pair%%:*}; N=${pair##*:}; D="exp3rt/$N"

    # 0. data (wait for a prep already running in the background, e.g. started by hand)
    while pgrep -f "exp3rt_prep.py $ds" >/dev/null; do sleep 60; done
    if [ ! -s "$D/items.json" ] || [ ! -s "$D/reviews.jsonl" ]; then
        say "$N: prep"; $PY -u exp3rt_prep.py "$ds" > "logs/exp3rt_prep_$N.log" 2>&1
    fi

    # 1. teacher (preference -> profile -> rationale); 'teacher.done' is written once all three finished
    if [ ! -f "$D/teacher.done" ]; then
        say "$N: teacher"; PATH="$VLLM_PATH" $VPY -u exp3rt_teacher.py "$N" all >> "logs/exp3rt_teacher_$N.log" 2>&1
        touch "$D/teacher.done"
    fi

    # 2. student training (3 epochs, one adapter per epoch)
    if [ ! -f "$D/student/train_log.json" ]; then
        # EXP3RT_NPROC=2: data-parallel training on the first 2 visible GPUs (same global batch of 32)
        if [ "${EXP3RT_NPROC:-1}" -gt 1 ]; then TRAIN="$PY -m torch.distributed.run --standalone --nproc_per_node $EXP3RT_NPROC"; else TRAIN="$PY"; fi
        say "$N: train (${EXP3RT_NPROC:-1} GPU)"; $TRAIN exp3rt_train.py "$N" >> "logs/exp3rt_train_$N.log" 2>&1
    fi

    # 3. inference, epoch selection on validation, test predictions
    if [ ! -f "probs/exp3rt_$N-H.json" ]; then
        say "$N: infer"; PATH="$VLLM_PATH" $VPY -u exp3rt_infer.py "$N" >> "logs/exp3rt_infer_$N.log" 2>&1
    fi
    say "$N: done"
done
say "all done"
