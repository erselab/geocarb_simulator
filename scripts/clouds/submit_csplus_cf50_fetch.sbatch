#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cf50
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_out/cf50_%A_%a.out
# Cloud Score+ ~50 m cloudy fractions for one 1 deg cell per array task (scripts/clouds/csplus_cf50_fetch.py).
#   DATES=results/clouds/csplus/s2_times_2022_cells10.csv EE_PROJECT=<id> sbatch --array=0-9 scripts/clouds/submit_csplus_cf50_fetch.sbatch
# Restartable: dates already on disk are skipped. EXTRA="--land" also saves the land share per cell.
# THREADS (default 4) sets parallel EE requests per task; use 2 with a %3 throttle if EE reports its concurrency limit.
set -euo pipefail
PY=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
CELL=$($PY -c "import pandas as pd; c=pd.read_csv('$DATES')[['cell_lat','cell_lon']].drop_duplicates().astype(int).values.tolist(); print('%d,%d' % tuple(c[$SLURM_ARRAY_TASK_ID]))")
echo "cell $CELL"
$PY -W ignore scripts/clouds/csplus_cf50_fetch.py --dates-csv "$DATES" --cell "$CELL" --threads ${THREADS:-4} ${EXTRA:-}
