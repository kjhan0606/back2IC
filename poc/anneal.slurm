#!/bin/bash
#SBATCH -J circ_anneal
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o anneal_%x.%j.log
# Annealed preconditioned Langevin posterior sampler. One config per submission via env.
# Partition priority h200>h100>a100>a40 (N=128 -> override to h200,a100).
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
: "${N:?}" "${DATA:?}" "${TAG:?}"
NOBJ=${NOBJ:-12}; OBJSTART=${OBJSTART:-0}; P=${P:-12}; PROBES=${PROBES:-8}
LEVELS=${LEVELS:-60}; STEPS=${STEPS:-20}; EPS0=${EPS0:-0.05}; CHAINS=${CHAINS:-64}
CHAINBATCH=${CHAINBATCH:-0}
LOWKCLAMP=${LOWKCLAMP:-0}; LBFGS=${LBFGS:-600}; OUT=${OUT:-$DATA}
POLISH=${POLISH:-0}; EPSPOLISH=${EPSPOLISH:-0.01}; PKLAMBDA=${PKLAMBDA:-0}
OMEGAM=${OMEGAM:-0.3}; AS=${AS:-2.0}
LM=""; [ -n "$LOADMAP" ] && LM="--load_map $LOADMAP"
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES | N=$N DATA=$DATA TAG=$TAG NOBJ=$NOBJ "\
"objstart=$OBJSTART P=$P levels=$LEVELS steps=$STEPS eps0=$EPS0 chains=$CHAINS clamp=$LOWKCLAMP $(date)"
$PY -u wp2_anneal.py --N $N --data $DATA --nobj $NOBJ --obj_start $OBJSTART --P $P \
    --probes $PROBES --levels $LEVELS --steps $STEPS --eps0 $EPS0 --chains $CHAINS \
    --chain_batch $CHAINBATCH --lowk_clamp $LOWKCLAMP --lbfgs_iters $LBFGS $LM \
    --polish_steps $POLISH --eps_polish $EPSPOLISH --pk_lambda $PKLAMBDA \
    --Omega_m $OMEGAM --A_s_1e9 $AS --tag $TAG --out $OUT
echo "=== exit $? $(date) ==="
