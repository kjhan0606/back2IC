#!/bin/bash
#SBATCH -J scsamp32
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 0-04:00:00
#SBATCH -o score_%x.%j.log
cd /home/kjhan/BACKUP/CIRCLE/poc
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
PY=/home/kjhan/miniconda3/envs/circle/bin/python
CKPT=${CKPT:-score_n32_C48.eqx}; TAG=${TAG:-SC32C48}; DATA=${DATA:-data32_pot}
NOBJ=${NOBJ:-12}; NS=${NS:-64}; P=${P:-12}
echo "host $(hostname) ckpt=$CKPT tag=$TAG data=$DATA nobj=$NOBJ ns=$NS $(date)"
$PY -u wp2_score.py --mode sample --N 32 --data $DATA --ckpt $CKPT \
    --nobj $NOBJ --n_samples $NS --batch 64 --P $P --tag $TAG --out $DATA
echo "=== exit $? $(date) ==="
