#!/bin/bash
#SBATCH -J circ_nuts
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o nuts_%x.%j.log
# NUTS sampler PoC (blackjax) -- one config per submission via --export env vars.
# Partition list = priority order (fastest GPU first): h200 > h100 > a100 > a40.
#
# N=32 dens-only validation (does NUTS reproduce calibrated N=32, with high ESS?):
#   sbatch -J nuts32 --export=ALL,N=32,DATA=data32_pot,NOBJ=12,P=12,WARMUP=200,\
# SAMPLES=200,MAXDBL=10,LBFGS=800,USEPOT=0,LOADMAP=,TAG=N32dens nuts.slurm
#
# N=128 dens-only (does NUTS fix the fixed-L blow-ups? reuse precomputed MAPs):
#   sbatch -J nuts128 --export=ALL,N=128,DATA=data128_vel,NOBJ=12,P=12,WARMUP=200,\
# SAMPLES=200,MAXDBL=8,LBFGS=800,USEPOT=0,LOADMAP=data128_vel/wp2_map_n128_densD,\
# TAG=N128dens nuts.slurm
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
PY=/home/kjhan/miniconda3/envs/circle/bin/python
: "${N:?}" "${DATA:?}" "${TAG:?}"
NOBJ=${NOBJ:-12}; P=${P:-12}; WARMUP=${WARMUP:-200}; SAMPLES=${SAMPLES:-200}
MAXDBL=${MAXDBL:-10}; LBFGS=${LBFGS:-800}; PROBES=${PROBES:-8}
USEPOT=${USEPOT:-0}; USEVEL=${USEVEL:-0}; LOWKCLAMP=${LOWKCLAMP:-0}
TGT=${TGT:-0.8}; OUT=${OUT:-$DATA}
LM=""; [ -n "$LOADMAP" ] && LM="--load_map $LOADMAP"
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES | N=$N DATA=$DATA TAG=$TAG "\
"NOBJ=$NOBJ P=$P WARMUP=$WARMUP SAMPLES=$SAMPLES MAXDBL=$MAXDBL USEPOT=$USEPOT LOADMAP=$LOADMAP"
$PY -u wp2_nuts.py --N $N --data $DATA --nobj $NOBJ --P $P --probes $PROBES \
    --warmup $WARMUP --samples $SAMPLES --max_doublings $MAXDBL \
    --target_accept $TGT --lowk_clamp $LOWKCLAMP --lbfgs_iters $LBFGS \
    --use-pot $USEPOT --use-vel $USEVEL $LM --tag $TAG --out $OUT --save_trace
echo "=== exit $? ==="
