#!/bin/bash
#SBATCH -J score48
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 1-12:00:00
#SBATCH -o score_%x.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/kjhan/miniconda3/envs/circle/bin/python
$PY -u wp2_score.py --mode train --N 32 --data data32_train \
    --ckpt score_n32_C48.eqx --T 1000 --C 48 --lr 2e-4 --batch 32 --epochs 500
echo "=== exit $? ==="
