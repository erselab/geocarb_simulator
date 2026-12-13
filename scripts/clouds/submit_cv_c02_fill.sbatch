#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cvc02fill
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_out/cvc02fill_%j.out
# Fill the texture-model (_c02) CV set: RUNS="shape:target ..." (day-grouped CV, same settings as E20). Existing
# outputs are skipped.
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R=results/clouds/predictor
for r in ${RUNS:?}; do
  sh=${r%%:*}; t=${r##*:}
  [ -f "$R/window_inst_${sh}_inst_g16g19_c02_${t}_metrics.json" ] && { echo "skip $r"; continue; }
  echo "$(date +%T) CV $sh $t c02"
  $P -u scripts/clouds/prototype_window_predictor.py --inst-dir $R/windows_inst --features inst --shape $sh \
     --target $t --c02 > slurm_out/cloudtrain_logs/cvc02_${sh}_${t}.log 2>&1 || echo "  FAILED"
done
echo "$(date +%T) done"
