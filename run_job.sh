#!/bin/bash
#SBATCH --job-name=train_sweeps
#SBATCH --partition=gpu_mig
#SBATCH --time=04:00:00
#SBATCH --nodes=1 
#SBATCH --gpus=1
#SBATCH --output=logs/train/%j.log
#SBATCH --error=logs/train/%j.log

# Activate environment
source /home/rstoffels/env/venv_gpu/bin/activate

# Avoid fragmentation
PYTORCH_ALLOC_CONF=expandable_segments:True

# Run script
time python run_sweep.py