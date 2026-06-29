#!/bin/bash
#SBATCH -J circ_gen128
#SBATCH -p h200,h100,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 3:00:00
#SBATCH -o gen_vel128.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES $(date)"
$PY -u wp2_gen_data.py --N 128 --n 12 --shard-size 12 --seed-start 3000000 --split test \
   --n-gal 10000 --gal-bias 1.5 --noise-frac-v 0.2 --save-clean --out data128_vel
echo "=== exit $? $(date) ==="
