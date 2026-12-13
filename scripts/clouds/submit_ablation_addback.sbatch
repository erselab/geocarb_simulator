#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cloudaddback
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_out/cloudaddback_%j.out
# Add-back runs for the neighbourhood-context ablation: local inputs + band-2 texture, plus ONE wide-context input --
# distance to the nearest cloudy pixel (local_dcloud) or the 21-px clear fraction (local_b21) -- to separate cloud
# proximity from cloud regime. 7 km day-grouped CV; QF=0 first, then selected. Existing outputs are skipped.
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R=results/clouds/predictor
L=slurm_out/cloudtrain_logs; mkdir -p $L
for st in "qf0_all local_dcloud" "qf0_all local_b21" "clear12 local_dcloud" "clear12 local_b21"; do
  set -- $st
  [ -f "$R/window_inst_inst_g16g19_c02_$2_$1_metrics.json" ] && { echo "skip $st"; continue; }
  echo "$(date +%T) CV 3x4 $1 c02 $2"
  $P -u scripts/clouds/prototype_window_predictor.py --inst-dir $R/windows_inst --features inst --shape 3x4 \
     --target $1 --c02 --inst-set $2 > $L/cvaddback_$1_$2.log 2>&1 || echo "  FAILED (see $L/cvaddback_$1_$2.log)"
done
echo "$(date +%T) done"
