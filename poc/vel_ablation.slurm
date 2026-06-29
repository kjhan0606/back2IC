#!/bin/bash
#SBATCH -J circ_ablt
#SBATCH -p h200,h100,a100,a40,a10
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 2:00:00
#SBATCH -o vel_ablation.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES"
echo "===== density-only MAP ====="
$PY -u wp2_hybrid_scalable.py --N 32 --data data32_vel --nobj 12 \
    --use-vel 0 --map_only --save_map --tag dens --out data32_vel --lbfgs_iters 800
echo "===== density + sparse v_los MAP ====="
$PY -u wp2_hybrid_scalable.py --N 32 --data data32_vel --nobj 12 \
    --use-vel 1 --map_only --save_map --tag vel --out data32_vel --lbfgs_iters 800
echo "=== exit $? ==="
