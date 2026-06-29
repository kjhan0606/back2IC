#!/bin/bash
#SBATCH -J nuts128
#SBATCH -p h200,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o nuts128_g%a.%j.log
#SBATCH --array=2
# N=128 NUTS, one object per array task (apples-to-apples vs fixed-L HMC L150dens:
# same data128_vel, P=64, reuse densD MAP, lowk_clamp=0). Partition h200,a100 only
# (N=128 OOM on h100/a40). Set --array to the object list, e.g. --array=2,5,8,9,1,3.
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
O=$SLURM_ARRAY_TASK_ID
WARMUP=${WARMUP:-150}; SAMPLES=${SAMPLES:-100}; MAXDBL=${MAXDBL:-8}
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES obj=$O N=128 NUTS warmup=$WARMUP samples=$SAMPLES maxdbl=$MAXDBL $(date)"
$PY -u wp2_nuts.py --N 128 --data data128_vel --obj_start $O --nobj 1 \
    --use-pot 0 --use-vel 0 --P 64 --probes 8 --lowk_clamp 0 \
    --warmup $WARMUP --samples $SAMPLES --max_doublings $MAXDBL \
    --load_map data128_vel/wp2_map_n128_densD --tag N128densg${O} \
    --out data128_vel --save_trace
echo "=== exit $? $(date) ==="
