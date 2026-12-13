#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cloudlocal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_out/cloudlocal_%j.out
# Ablation without neighbourhood cloud context (--inst-set local: footprint-scale ABI clear-sky-mask inputs and band-2
# texture <= 7.5 km). Final fits first (needed by the hourly-grid sweep test), then day-grouped CV with texture
# (tag _c02_local) and without (tag _local). Steps whose outputs exist are skipped. MODE=fit | cv | all (default).
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R=results/clouds/predictor
L=slurm_out/cloudtrain_logs; mkdir -p $L
MODE=${MODE:-all}
[ "$MODE" != cv ] && for st in "3x4 abp12,clear12,qf0_all" "1x1 abp_all,clear_all,qf0_all"; do
  set -- $st
  z=""; [ "$1" != "3x4" ] && z="_$1"
  need=""
  for t in ${2//,/ }; do [ -f results/clouds/models/window_inst_${t}${z}_c02_local.joblib ] || need="$need,$t"; done
  need=${need#,}
  [ -z "$need" ] && { echo "skip fit $st"; continue; }
  echo "$(date +%T) fit local+c02 $1 $need"
  $P -u scripts/clouds/fit_window_model.py --shape $1 --targets $need --c02 --inst-set local \
     > $L/fit_c02_local_$1.log 2>&1 || echo "  FAILED (see $L/fit_c02_local_$1.log)"
done
[ "$MODE" != fit ] && for st in "3x4 qf0_all c02" "3x4 clear12 c02" "3x4 abp12 c02" "3x4 qf0_all none" "3x4 clear12 none" "3x4 abp12 none" \
          "1x1 qf0_all c02" "1x1 clear_all c02"; do
  set -- $st
  s="_inst"; [ "$1" != "3x4" ] && s="${s}_$1"
  if [ "$3" = c02 ]; then A="--c02"; T="_c02_local"; else A=""; T="_local"; fi
  [ -f "$R/window${s}_inst_g16g19${T}_$2_metrics.json" ] && { echo "skip CV $st"; continue; }
  echo "$(date +%T) CV local $st"
  $P -u scripts/clouds/prototype_window_predictor.py --inst-dir $R/windows_inst --features inst --shape $1 \
     --target $2 $A --inst-set local > $L/cvlocal_$1_$2_$3.log 2>&1 || echo "  FAILED (see $L/cvlocal_$1_$2_$3.log)"
done
echo "$(date +%T) done"
