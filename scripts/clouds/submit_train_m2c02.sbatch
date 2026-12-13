#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cloudm2c02
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_out/cloudm2c02_%j.out
# Day-grouped CV of the standard window models with BOTH MERRA-2 (--met merra2) and ABI band-2 texture (--c02),
# to test whether the two sources add. Compare with ABI-only, _m2 and _c02 runs. CV only, no final fits.
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R=results/clouds/predictor
L=slurm_out/cloudtrain_logs; mkdir -p $L
for st in "3x4 qf0_all" "3x4 clear12" "3x4 abp12" "2x2 qf0_all" "2x2 clear_all" "1x1 qf0_all" "1x1 clear_all"; do
  set -- $st
  s="_inst"; [ "$1" != "3x4" ] && s="${s}_$1"
  [ -f "$R/window${s}_inst_g16g19_m2_c02_$2_metrics.json" ] && { echo "skip $st"; continue; }
  echo "$(date +%T) CV+M2+C02 $st"
  $P -u scripts/clouds/prototype_window_predictor.py --inst-dir $R/windows_inst --features inst --shape $1 \
     --target $2 --c02 --met merra2 > $L/cvm2c02_$1_$2.log 2>&1 || echo "  FAILED (see $L/cvm2c02_$1_$2.log)"
done
echo "$(date +%T) done"
