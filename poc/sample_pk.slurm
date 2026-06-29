#!/bin/bash
#SBATCH -J spk
#SBATCH -p h200,h100,a100,a40
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH -o sample_pk.%j.log
PY=/home/kjhan/miniconda3/envs/circle/bin/python
cd /home/kjhan/BACKUP/CIRCLE/poc
$PY -u wp2_sample_pk.py --ckpt score_n128_e1.eqx --objs 0,2,8,11 --n_samples 12 --batch 4
