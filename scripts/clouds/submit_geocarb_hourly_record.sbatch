#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=gcrecord
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=10:00:00
#SBATCH --output=slurm_out/gcrecord_%A_%a.out
# Multi-year hourly record on the 0.05 deg GeoCarb grid (geocarb_hourly_grid.py --save-features): one calendar month
# per array task, every day of it, the first ABI scan of each UTC hour 09-23, the 24 ABI-only and band-2-texture
# window models, and all model inputs and geometry (for simulated trace-gas observations later). Days whose output
# exists are skipped, so a task can simply be resubmitted.
#   FIRST=2022-01 sbatch --array=0-47%4 scripts/clouds/submit_geocarb_hourly_record.sbatch      # task i = FIRST + i months
#   (a second array on atmos2: sbatch -p atmos2 --array=24-47%4 ...; give each array a disjoint task range)
#   10-min sample (every scan, model outputs only):
#     FIRST=2023-01 OUT=results/clouds/geocarb_10min PREFIX=scans FEATURES=--every-scan sbatch --array=0,3,6,9%4 ...
#   REDO_FALLBACK=1 also reruns days written with the same-day-of-2022 albedo fallback (after new MCD43C3 arrives)
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
PY=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
FIRST=${FIRST:-2022-01}
PREFIX=${PREFIX:-hourly}            # output file prefix (scans for --every-scan)
FEATURES=${FEATURES---save-features}  # mode flags for geocarb_hourly_grid.py
MONTH=$(date -d "${FIRST}-01 +${SLURM_ARRAY_TASK_ID} month" +%Y-%m)
OUT=${OUT:-results/clouds/geocarb_hourly_record}/${MONTH%-*}
mkdir -p "$OUT"
MODELS=$($PY -c "import sys; sys.path.insert(0, 'scripts/clouds'); import geocarb_hourly_grid as g; \
print(','.join(g.BASE + [m + '_c02' for m in g.BASE]))" 2>/dev/null)
NDAYS=$(date -d "${MONTH}-01 +1 month -1 day" +%d)
echo "$MONTH ($NDAYS days) on $(hostname) -> $OUT"
fail=0
for d in $(seq -w 1 "$NDAYS"); do
    DATE=${MONTH}-$d
    if [ -n "${REDO_FALLBACK:-}" ] && [ -f "$OUT/${PREFIX}_${DATE}.nc" ] && $PY -c "import sys, netCDF4; \
sys.exit(0 if 'same day of 2022' in netCDF4.Dataset(sys.argv[1]).albedo_date else 1)" "$OUT/${PREFIX}_${DATE}.nc" 2>/dev/null; then
        echo "redo $DATE (was run with the 2022 albedo fallback)"; rm -f "$OUT/${PREFIX}_${DATE}.nc"
    fi
    [ -f "$OUT/${PREFIX}_${DATE}.nc" ] && { echo "skip $DATE"; continue; }
    TMP=${TMPDIR:-/tmp}/gcrecord_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"
    $PY -u scripts/clouds/geocarb_hourly_grid.py --date "$DATE" --workers "$SLURM_CPUS_PER_TASK" --tmp "$TMP" \
        --out-dir "$OUT" --models "$MODELS" $FEATURES ${EXTRA_ARGS:-} 2>&1 | grep -v getfattr \
        || { echo "FAILED $DATE"; fail=$((fail + 1)); }
    rm -rf "$TMP"
done
echo "done $MONTH, $fail failed days"
