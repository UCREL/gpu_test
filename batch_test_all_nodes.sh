#!/bin/bash
#SBATCH --output=log/gpu_test_%A/test_%a.log
#SBATCH --partition=a2000-5m,a5000-5m
#SBATCH --array=0-20

srun python main.py --base-model jhu-clsp/ettin-encoder-17m