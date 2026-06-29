#!/bin/bash
# Calibration-extension experiment: re-sample 3 representative N=128 objects
# at tau=6 but measuring z over the P=64 lowest-k modes (was P=12), to test
# whether mid-k modes are calibrated too. Reuses the pre-baked MAP (--load_map,
# skips L-BFGS); HMC cost is independent of P. --save_trace now dumps (n,64).
# Objects: 4 (worst z=4.59), 8 (mid z=2.24), 6 (best z=0.58).
PY=/home/kjhan/miniconda3/envs/circle/bin/python
cd "$(dirname "$0")"
for o in 4 8 6; do
  log=hmc128_pk64g${o}.log
  nohup srun -p h200,h100 --gres=gpu:1 -c 8 -t 7-00:00:00 -J pk64g${o} \
    $PY -u wp2_hybrid_scalable.py --N 128 --data ./data128 \
    --warm data128/wp2_cnn_pred.npz --nobj 1 --obj_start ${o} \
    --load_map wp2_map_n128_g${o} \
    --probes 64 --warmup 15 --samples 60 --traj 6.0 --L_cap 0 \
    --P 64 --save_trace --tag pk64g${o} \
    > ${log} 2>&1 &
  echo "submitted obj ${o} -> ${log} (PID $!)"
  sleep 1
done
echo "all 3 pk64 jobs submitted"
