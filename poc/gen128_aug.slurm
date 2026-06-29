#!/bin/bash
#SBATCH -J gen128aug
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 6:00:00
#SBATCH -o gen128aug_%A_%a.log
#SBATCH --array=0-6
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/kjhan/miniconda3/envs/circle/bin/python
SEED=$((10000000 + SLURM_ARRAY_TASK_ID * 1000000))
echo "host $(hostname) task=$SLURM_ARRAY_TASK_ID seed_start=$SEED $(date)"
# density-only (s, d_obs); NO --save-clean (training doesn't use it); same noise/dtype as orig
$PY -u wp2_gen_data.py --N 128 --n 1000 --shard-size 128 --seed-start $SEED \
    --split train --noise-frac 0.2 --dtype float32 --out data128
echo "=== exit $? $(date) ==="
