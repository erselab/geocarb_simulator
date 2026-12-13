#!/bin/bash
#SBATCH --partition=atmos2
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=gcanim
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/gcanim_%A_%a.out
# Weekly GIFs of the hourly P(clear) maps (animate_hourly_grid.py), one model variant per array task:
#   sbatch --array=0-2 scripts/clouds/submit_animate_hourly.sbatch      (0 c02, 1 m2_c02, 2 abi)
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
V=(c02 m2_c02 abi)
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/animate_hourly_grid.py --variant ${V[$SLURM_ARRAY_TASK_ID]}
