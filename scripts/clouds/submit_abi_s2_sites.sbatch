#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=s2sites
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_out/s2sites_%A_%a.out
# Model + raw-ABI clear fractions at the Frankenberg Sentinel-2 sites near 10:30 LST (abi_s2_sites.py), one month per
# task; task 0 = FIRST (default 2021-12, the first 4-level ACM month). Months whose output exists are skipped.
#   sbatch --array=0-17%4 scripts/clouds/submit_abi_s2_sites.sbatch
#   sbatch -p atmos2 --array=18-59%4 scripts/clouds/submit_abi_s2_sites.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
FIRST=${FIRST:-2021-12}
MONTH=$(date -d "${FIRST}-01 +${SLURM_ARRAY_TASK_ID} month" +%Y-%m)
[ -f results/clouds/s2_sites/abi_sites_${MONTH}.nc ] && { echo "skip $MONTH"; exit 0; }
TMP=${TMPDIR:-/tmp}/s2sites_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$MONTH on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/abi_s2_sites.py \
    --month "$MONTH" --workers 5 --tmp "$TMP" ${EXTRA_ARGS:-}
