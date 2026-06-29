#!/bin/bash
#SBATCH -J circ_genpot
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -t 1:00:00
#SBATCH -o gen_pot.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES"
# N=32 test set with the FULL-GRID z=0 velocity potential field (pot_obs).
# Same seed-start as data32_vel so the underlying realizations match.
$PY wp2_gen_data.py --N 32 --n 12 --shard-size 12 --seed-start 3000000 --split test \
   --gen-pot --noise-frac-pot 0.2 --save-clean --out data32_pot
echo "=== exit $? ==="
