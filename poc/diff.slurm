#!/bin/bash
#SBATCH -J circ_diff
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 7-00:00:00
#SBATCH -o diff_%x.%j.log
# Training-free Diffusion Posterior Sampling PoC. One config per submission via env.
# Partition priority: h200 > h100 > a100 > a40 (N=128 -> override to h200,a100).
#   sbatch -J diff32 --export=ALL,N=32,DATA=data32_pot,NOBJ=12,P=12,T=400,ZETA=0.5,\
# NSAMP=200,BATCH=20,TAG=D32,OUT=data32_pot diff.slurm
cd /home/kjhan/BACKUP/CIRCLE/poc
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
: "${N:?}" "${DATA:?}" "${TAG:?}"
NOBJ=${NOBJ:-12}; P=${P:-12}; T=${T:-400}; ZETA=${ZETA:-0.5}
NSAMP=${NSAMP:-200}; BATCH=${BATCH:-20}; BMAX=${BMAX:-0.02}
OBJSTART=${OBJSTART:-0}; OUT=${OUT:-$DATA}
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES | N=$N DATA=$DATA TAG=$TAG NOBJ=$NOBJ "\
"objstart=$OBJSTART P=$P T=$T ZETA=$ZETA NSAMP=$NSAMP BATCH=$BATCH $(date)"
$PY -u wp2_diffusion.py --N $N --data $DATA --nobj $NOBJ --obj_start $OBJSTART \
    --P $P --T $T --zeta $ZETA --beta_max $BMAX --n_samples $NSAMP --batch $BATCH \
    --tag $TAG --out $OUT
echo "=== exit $? $(date) ==="
