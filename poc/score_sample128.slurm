#!/bin/bash
#SBATCH -J scsamp128
#SBATCH -p h200,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-08:00:00
#SBATCH -o score_%x.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
NOBJ=${NOBJ:-12}; NS=${NS:-32}; P=${P:-12}; BATCH=${BATCH:-4}
echo "host $(hostname) N=128 ckpt=score_n128.eqx nobj=$NOBJ ns=$NS batch=$BATCH $(date)"
$PY -u wp2_score.py --mode sample --N 128 --data data128 --ckpt score_n128.eqx \
    --nobj $NOBJ --n_samples $NS --batch $BATCH --P $P --tag SC128 --out data128
echo "=== exit $? $(date) ==="
