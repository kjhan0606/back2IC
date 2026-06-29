#!/bin/bash
#SBATCH -J circ_genvel
#SBATCH -p h200,h100,a100,a40,a10
#SBATCH --gres=gpu:1
#SBATCH -t 1:00:00
#SBATCH -o gen_vel.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES"
$PY wp2_gen_data.py --N 32 --n 12 --shard-size 12 --seed-start 3000000 --split test \
   --n-gal 2000 --gal-bias 1.5 --noise-frac-v 0.2 --save-clean --out data32_vel
echo "=== exit $? ==="
