#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=cloudtrain
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_out/cloudtrain_%j.out
# All clear-sky screening models: day-grouped cross-validation (prototype_window_predictor.py) and final fits
# (fit_window_model.py) for window sizes 3x4 (~7 km), 2x2 (~4 km), 1x2 (~3 km), 1x1 (~2 km); targets
#   A-band clear (abp12/abp10 for 3x4, abp_all), selected for retrieval (clear12/clear10, clear_all), QF=0 (qf0_all);
# standard models (with land / water inputs) and cloud-only *_pureland models. Steps whose outputs exist are skipped.
#   sbatch scripts/clouds/submit_train_all.sbatch
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R=results/clouds/predictor
M=results/clouds/models
L=slurm_out/cloudtrain_logs; mkdir -p $L

cv() {  # shape target pure(0/1)
  local sh=$1 t=$2 pl=$3
  local st="_inst"; [ "$sh" != "3x4" ] && st="${st}_${sh}"; st="${st}_inst_g16g19"; [ "$pl" = 1 ] && st="${st}_pureland"
  local out="$R/window${st}_${t}_metrics.json"
  if [ -f "$out" ]; then echo "skip CV $sh $t pure=$pl"; return; fi
  echo "$(date +%T) CV $sh $t pure=$pl"
  $P -u scripts/clouds/prototype_window_predictor.py --inst-dir $R/windows_inst --features inst --shape $sh \
     $([ "$pl" = 1 ] && echo --pure-land) --target $t > $L/cv_${sh}_${t}_${pl}.log 2>&1 || echo "  FAILED (see $L)"
}
fit() {  # shape pure targets
  local sh=$1 pl=$2 ts=$3 need=""
  for t in ${ts//,/ }; do
    local n="$M/window_inst_${t}"; [ "$sh" != "3x4" ] && n="${n}_${sh}"; [ "$pl" = 1 ] && n="${n}_pureland"
    [ -f "$n.json" ] || need="${need:+$need,}$t"
  done
  if [ -z "$need" ]; then echo "skip fit $sh pure=$pl $ts"; return; fi
  echo "$(date +%T) fit $sh pure=$pl $need"
  $P -u scripts/clouds/fit_window_model.py --shape $sh $([ "$pl" = 1 ] && echo --pure-land) --targets $need \
     > $L/fit_${sh}_${pl}.log 2>&1 || echo "  FAILED (see $L)"
}

for pl in 0 1; do
  for t in abp12 abp10 clear12 clear10 qf0_all; do cv 3x4 $t $pl; done
  fit 3x4 $pl abp12,abp10,clear12,clear10,qf0_all
  for sh in 2x2 1x2 1x1; do
    for t in abp_all clear_all qf0_all; do cv $sh $t $pl; done
    fit $sh $pl abp_all,clear_all,qf0_all
  done
done
echo "$(date +%T) done"; ls $M
