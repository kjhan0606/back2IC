#!/bin/bash
# Launch N=128 multi-object HMC calibration shards, one job (one GPU) per object.
# Each writes wp2_hybrid_n128_g{o}.npz (carries obj_idx) -> merge with wp2_merge_shards.py.
PY=/home/kjhan/miniconda3/envs/circle/bin/python
NOBJ=${1:-12}          # number of objects (obj 0..NOBJ-1)
cd "$(dirname "$0")"
for o in $(seq 0 $((NOBJ-1))); do
  log=hmc128_g${o}.log
  nohup srun -p h200,h100 --gres=gpu:1 -c 8 -t 06:00:00 -J n128g${o} \
    $PY -u wp2_hybrid_scalable.py --N 128 --data ./data128 \
    --warm data128/wp2_cnn_pred.npz --nobj 1 --obj_start ${o} \
    --probes 64 --lbfgs_iters 600 --pmap_iters 200 \
    --warmup 20 --samples 60 --traj 2.0 --L_cap 0 \
    --save_map --tag g${o} \
    > ${log} 2>&1 &
  echo "submitted obj ${o} -> ${log} (PID $!)"
  sleep 1
done
echo "all ${NOBJ} jobs submitted"
