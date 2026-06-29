#!/bin/bash
#SBATCH -J gen32tr
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 4:00:00
#SBATCH -o gen32tr.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
# Phase-2 training data: density-only (s, d_obs) pairs, same noise-frac as test (0.2).
$PY -u wp2_gen_data.py --N 32 --n 8000 --shard-size 1000 --seed-start 5000000 \
    --split train --noise-frac 0.2 --save-clean --out data32_train
$PY -u wp2_gen_data.py --N 32 --n 1000 --shard-size 1000 --seed-start 7000000 \
    --split val --noise-frac 0.2 --save-clean --out data32_train
echo "=== exit $? ==="
