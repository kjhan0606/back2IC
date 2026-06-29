#!/bin/bash
#SBATCH -J ens128
#SBATCH -p h200,a100
#SBATCH --gres=gpu:4
#SBATCH -c 16
#SBATCH -t 1-00:00:00
#SBATCH -o score_%x_%A_%a.log
#SBATCH --array=0-2
# Ensemble of N=128 amortized score nets, each trained DATA-PARALLEL across 4 GPUs.
# Pinned to h200/a100 (>=1TB host RAM) because each job holds the ~384GB train set resident.
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
SEED=$SLURM_ARRAY_TASK_ID
CKPT=score_n128_e${SEED}.eqx
EPOCHS=${EPOCHS:-70}
echo "host $(hostname) gpus=$CUDA_VISIBLE_DEVICES member=$SEED ckpt=$CKPT epochs=$EPOCHS $(date)"
$PY -u wp2_score.py --mode train --N 128 --data data128 --ckpt $CKPT \
    --C 32 --batch 16 --epochs $EPOCHS --lr 2e-4 --T 1000 --seed $SEED
echo "=== exit $? $(date) ==="
