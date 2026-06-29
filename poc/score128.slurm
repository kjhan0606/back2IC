#!/bin/bash
#SBATCH -J score128
#SBATCH -p h200,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o score_%x.%j.log
# Phase 2 amortized conditional diffusion (score net) at N=128 (production res).
# Partition h200,a100 only (80GB; N=128 3D U-Net activations are large).
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
C=${C:-32}; BATCH=${BATCH:-4}; EPOCHS=${EPOCHS:-150}; LR=${LR:-2e-4}; T=${T:-1000}
CKPT=${CKPT:-score_n128.eqx}
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES | N=128 C=$C batch=$BATCH epochs=$EPOCHS T=$T ckpt=$CKPT $(date)"
$PY -u wp2_score.py --mode train --N 128 --data data128 \
    --ckpt $CKPT --T $T --C $C --lr $LR --batch $BATCH --epochs $EPOCHS
echo "=== exit $? $(date) ==="
