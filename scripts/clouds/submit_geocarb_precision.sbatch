#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=gcprec
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/gcprec_%j.out
# Random-error precision on every hourly P(clear) day (geocarb_precision.py), 6 days at a time. ARGS passes extra
# options (e.g. "--target clear_all"); existing outputs are skipped.
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
export OMP_NUM_THREADS=1
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
mkdir -p slurm_out/gcprec
for d in $(cat results/clouds/geocarb_hourly_dates.txt); do
  [ -f results/clouds/geocarb_precision/precision_$d.nc ] && [ -z "${ARGS:-}" ] && continue
  echo $d
done | xargs -P 6 -I{} sh -c "$P -u scripts/clouds/geocarb_precision.py --date {} ${ARGS:-} > slurm_out/gcprec/{}.log 2>&1 || echo FAILED {}"
echo "$(date +%T) done; $(ls results/clouds/geocarb_precision/precision_20??-??-??.nc | wc -l) files"
