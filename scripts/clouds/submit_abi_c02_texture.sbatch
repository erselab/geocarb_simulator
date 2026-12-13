#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=c02tex
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/c02tex_%A_%a.out
# ABI band-2 0.5 km texture around every OCO-3 window (abi_c02_texture.py), one month per array task:
#   MONTHS="2021-12 ..." sbatch --array=0-37%4 scripts/clouds/submit_abi_c02_texture.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator/scripts/clouds
read -ra M <<< "${MONTHS}"
MONTH=${M[$SLURM_ARRAY_TASK_ID]}
echo "$MONTH on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u abi_c02_texture.py --month "$MONTH" --threads 6
