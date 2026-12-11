#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=geoscarb
#SBATCH --nodes=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/geoscarb_%A_%a.out
# GEOS carbon XCO2 (vPRE default; EXTRA_ARGS="--product vNRT" for XCO2 + XCH4) over the tropical Americas box, one day per array task:
#   DATES="2022-01-10 ..." sbatch --array=0-27%4 scripts/clouds/submit_geos_carb.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra D <<< "${DATES}"
DATE=${D[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/geoscarb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/geos_carb.py --date "$DATE" --threads 9 --tmp "$TMP" ${EXTRA_ARGS:-}
