#!/bin/bash
#SBATCH -J hmc128dL
#SBATCH -p h200,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o hmc128_densL_g%a.%j.log
#SBATCH --array=0-11
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
O=$SLURM_ARRAY_TASK_ID
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES obj=$O DENS-LONG $(date)"
$PY -u wp2_hybrid_scalable.py --N 128 --data data128_vel --obj_start $O --nobj 1 \
    --use-vel 0 --P 64 --warmup 30 --samples 120 --traj 8 --probes 8 \
    --load_map data128_vel/wp2_map_n128_densD --tag L150densg${O} --out data128_vel \
    --save_trace
echo "=== exit $? $(date) ==="
