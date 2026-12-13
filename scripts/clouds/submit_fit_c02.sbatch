#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cloudfitc02
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_out/cloudfitc02_%j.out
# Final fits (fit_window_model.py) of the band-2 texture window models, all four sizes, targets A-band clear,
# selected and QF=0, for the hourly GeoCarb grid (geocarb_hourly_grid.py). VARIANT=c02 (texture) or m2c02
# (texture + MERRA-2). Models whose .joblib exists are skipped.
#   VARIANT=c02 sbatch scripts/clouds/submit_fit_c02.sbatch
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
L=slurm_out/cloudtrain_logs; mkdir -p $L
V=${VARIANT:-c02}
if [ "$V" = m2c02 ]; then ARGS="--c02 --met merra2"; SUF=_m2_c02; else ARGS="--c02"; SUF=_c02; fi
for st in "3x4 abp12,clear12,qf0_all" "2x2 abp_all,clear_all,qf0_all" "1x2 abp_all,clear_all,qf0_all" "1x1 abp_all,clear_all,qf0_all"; do
  set -- $st
  z=""; [ "$1" != "3x4" ] && z="_$1"
  need=""
  for t in ${2//,/ }; do [ -f results/clouds/models/window_inst_${t}${z}${SUF}.joblib ] || need="$need,$t"; done
  need=${need#,}
  [ -z "$need" ] && { echo "skip $st"; continue; }
  echo "$(date +%T) fit $V $1 $need"
  $P -u scripts/clouds/fit_window_model.py --shape $1 --targets $need $ARGS > $L/fit${SUF}_$1.log 2>&1 \
    || echo "  FAILED (see $L/fit${SUF}_$1.log)"
done
echo "$(date +%T) done"
