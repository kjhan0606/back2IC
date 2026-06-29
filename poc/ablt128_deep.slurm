#!/bin/bash
#SBATCH -J circ_deep128
#SBATCH -p h200,h100,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH -o ablt128_deep.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES $(date)"
OBJ_START=${OBJ_START:-0}; NOBJ=${NOBJ:-6}; PMAP=${PMAP:-300}
echo "===== DEEP density-only MAP (lbfgs 1000 + pmap $PMAP) obj $OBJ_START..+$NOBJ ====="
$PY -u wp2_hybrid_scalable.py --N 128 --data data128_vel --obj_start $OBJ_START --nobj $NOBJ \
    --use-vel 0 --map_only --save_map --tag densD --out data128_vel \
    --lbfgs_iters 1000 --pmap_iters $PMAP
echo "===== DEEP density + sparse v_los MAP ====="
$PY -u wp2_hybrid_scalable.py --N 128 --data data128_vel --obj_start $OBJ_START --nobj $NOBJ \
    --use-vel 1 --map_only --save_map --tag velD --out data128_vel \
    --lbfgs_iters 1000 --pmap_iters $PMAP
echo "=== exit $? $(date) ==="
