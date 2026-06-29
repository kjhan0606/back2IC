#!/bin/bash
#SBATCH -J circ_potarm
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o pot_arm_%x.%j.log
# One ablation arm (density-only or density+potential), all 12 N=32 objects.
# Submit two concurrently:
#   sbatch -J Pdens --export=ALL,USEPOT=0,TAG=Pdens pot_arm.slurm
#   sbatch -J Ppot  --export=ALL,USEPOT=1,TAG=Ppot  pot_arm.slurm
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES  USEPOT=$USEPOT TAG=$TAG"
$PY -u wp2_hybrid_scalable.py --N 32 --data data32_pot --nobj 12 --P 12 \
    --warmup 30 --samples 120 --traj 8 --probes 8 --out data32_pot \
    --save_trace --lbfgs_iters 800 --use-pot $USEPOT --tag $TAG
echo "=== exit $? ==="
