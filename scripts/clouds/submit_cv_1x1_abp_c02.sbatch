#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cvabp1x1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --time=6:00:00
#SBATCH --output=slurm_out/cvabp1x1_%j.out
# Day-grouped CV of the 2 km A-band-clear texture model (missing from the E20 CV set; needed for the per-target
# importance comparison).
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R=results/clouds/predictor
$P -u scripts/clouds/prototype_window_predictor.py --inst-dir $R/windows_inst --features inst --shape 1x1 \
   --target abp_all --c02 > slurm_out/cloudtrain_logs/cvc02_1x1_abp_all.log 2>&1
echo "$(date +%T) done rc=$?"
