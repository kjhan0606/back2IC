#!/bin/bash
#SBATCH -J ens1g
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 1-12:00:00
#SBATCH -o score_%x_%A_%a.log
#SBATCH --array=0-2
# Single-GPU ensemble (multi-GPU SPMD crashed: CUDA illegal address / NVLink fabric).
# Streaming shard-by-shard loader -> ~2GB resident RAM, so safe on any node / co-location
# (slurm --mem is NOT enforced on this cluster). Scatters across all 4 partitions.
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
SEED=$SLURM_ARRAY_TASK_ID
echo "host $(hostname) gpu=$CUDA_VISIBLE_DEVICES member=$SEED $(date)"
$PY -u wp2_score.py --mode train --N 128 --data data128 --ckpt score_n128_e${SEED}.eqx \
    --C 32 --batch 4 --epochs 40 --lr 2e-4 --T 1000 --seed $SEED
echo "=== exit $? $(date) ==="
