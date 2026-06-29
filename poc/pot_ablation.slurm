#!/bin/bash
#SBATCH -J circ_potablt
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 6:00:00
#SBATCH -o pot_ablation.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES"
COMMON="--N 32 --data data32_pot --nobj 12 --P 12 --warmup 30 --samples 120 \
        --traj 8 --probes 8 --out data32_pot --save_trace --lbfgs_iters 800"
echo "===== density-only HMC ====="
$PY -u wp2_hybrid_scalable.py $COMMON --use-pot 0 --tag Pdens
echo "===== density + full-grid velocity potential HMC ====="
$PY -u wp2_hybrid_scalable.py $COMMON --use-pot 1 --tag Ppot
echo "=== exit $? ==="
