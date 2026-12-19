#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cellpix
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/cellpix_%A_%a.out
# ABI model P at every 0.05 deg point of one 1 deg cell, at the scan nearest each Sentinel-2 sensing time
# (abi_cell_pixels.py), for the point-level and footprint-size comparisons with csplus_scale_boxes.py.
# One cell per task, taken from the unique cells of CASES (cell_lat, cell_lon, date, time_utc).
#   CASES=results/clouds/csplus/s2_times_2022_cells10.csv sbatch --array=0-9 scripts/clouds/submit_abi_cell_pixels.sbatch
#   optional: OUTDIR=<dir> MODELS=<list> EXTRA="--save-features"
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
PY=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
CASES=${CASES:-results/clouds/csplus/s2_times_2022_cells10.csv}
CELL=$($PY -c "import pandas as pd; c=pd.read_csv('$CASES')[['cell_lat','cell_lon']].drop_duplicates().values[$SLURM_ARRAY_TASK_ID]; print(f'{c[0]:g},{c[1]:g}')")
OUT=${OUTDIR:-results/clouds/csplus/abi_cell_pixels_s2dates}/abi_cell_pixels_${CELL/,/_}.csv
[ -f "$OUT" ] && { echo "skip $CELL"; exit 0; }
mkdir -p "$(dirname "$OUT")"
export TMPDIR=${TMPDIR:-/tmp}/cellpix_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
echo "$CELL on $(hostname)"
$PY -u scripts/clouds/abi_cell_pixels.py --cases-csv "$CASES" --cell "$CELL" --out "$OUT" \
    --models ${MODELS:-clear_all_1x1_c02,clear_all_1x2_c02,clear_all_2x2_c02,qf0_all_1x1_c02,qf0_all_1x2_c02,qf0_all_2x2_c02,qf0_all_c02} ${EXTRA:-}
