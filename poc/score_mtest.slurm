#!/bin/bash
#SBATCH -J mtest
#SBATCH -p h200,a100,h100
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH -t 0:30:00
#SBATCH -o score_%x.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpus=$CUDA_VISIBLE_DEVICES $(date)"
$PY -u wp2_score.py --mode train --N 32 --data data32_train --ckpt /tmp/mtest_n32.eqx \
    --C 32 --batch 8 --epochs 1 --T 1000
echo "=== exit $? $(date) ==="
