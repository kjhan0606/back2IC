#!/bin/bash
# P=64 calibration extension for the remaining 9 objects (0,1,2,3,5,7,9,10,11);
# obj 4,8,6 already done. Promotes the 3-object mid-k spread-check to a
# population mid-k calibration number. Reuses pre-baked MAP (--load_map).
PY=/home/kjhan/miniconda3/envs/circle/bin/python
cd "$(dirname "$0")"
for o in 0 1 2 3 5 7 9 10 11; do
  log=hmc128_pk64g${o}.log
  nohup srun -p h200,h100,a100,a40 --gres=gpu:1 -c 8 -t 7-00:00:00 -J pk64g${o} \
    $PY -u wp2_hybrid_scalable.py --N 128 --data ./data128 \
    --warm data128/wp2_cnn_pred.npz --nobj 1 --obj_start ${o} \
    --load_map wp2_map_n128_g${o} \
    --probes 64 --warmup 15 --samples 60 --traj 6.0 --L_cap 0 \
    --P 64 --save_trace --tag pk64g${o} \
    > ${log} 2>&1 &
  echo "submitted obj ${o} -> ${log} (PID $!)"
  sleep 1
done
echo "all 9 pk64-rest jobs submitted"
