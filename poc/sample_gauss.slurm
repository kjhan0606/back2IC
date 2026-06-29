#!/bin/bash
#SBATCH -J sgauss
#SBATCH -p h200,h100,a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o sample_gauss.%j.log
PY=/home/kjhan/miniconda3/envs/circle/bin/python
cd /home/kjhan/BACKUP/CIRCLE/poc
$PY -u wp2_sample_gauss.py --ckpt score_n128_e1.eqx --objs 0,2,8,11 --n_samples 12 --batch 4
