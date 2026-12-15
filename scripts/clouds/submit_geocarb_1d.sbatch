#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=gc1d
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=slurm_out/gc1d_%j.out
# 1D GERT retrievals (geocarb_1d_retrieval.py): CHUNKS chunks of N soundings per date, NPAR processes at once.
# DATES defaults to every hourly-grid day; OUT / ARGS / LOGDIR pass through (GERT_ROOT too). Existing chunk files are skipped.
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
export OMP_NUM_THREADS=1
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
OUT=${OUT:-results/clouds/geocarb_1d}
N=${N:-5}; CHUNKS=${CHUNKS:-4}; NPAR=${NPAR:-14}
DATES=${DATES:-$(cat results/clouds/geocarb_hourly_dates.txt)}
LOGDIR=${LOGDIR:-slurm_out/gc1d_$(basename $OUT)}
mkdir -p $LOGDIR $OUT
for d in ${DATES//,/ }; do for c in $(seq 0 $((CHUNKS-1))); do
  cc=$(printf %03d $c)
  [ -f $OUT/ret_${d}_${cc}.nc ] && continue
  echo "$d $c"
done; done | xargs -P $NPAR -L 1 sh -c "$P -u scripts/clouds/geocarb_1d_retrieval.py --date \$0 --chunk \$1 --n $N --solver ss --tint 5,10,20,40 --out $OUT ${ARGS:-} > $LOGDIR/\$0_\$1.log 2>&1 || echo FAILED \$0 \$1"
echo "$(date +%T) done; $(ls $OUT/ret_*.nc | wc -l) files"
