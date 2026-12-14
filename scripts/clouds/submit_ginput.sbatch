#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=ginput
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=slurm_out/ginput_%j.out
# TCCON (ginput) priors at the 1D-retrieval soundings, NPAR days at a time (OPeNDAP-bound, little CPU):
#   sbatch scripts/clouds/submit_ginput.sbatch                          # all sounding days
#   SOUNDINGS=results/clouds/geoscarb_prof/pool.csv OUT=results/clouds/ginput_pool sbatch ...
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
G=/gpfs/fs1/home/scrowel3/miniforge3/envs/ginput/bin/python
SND=${SOUNDINGS:-results/clouds/geocarb_1d/soundings.csv}
OUT=${OUT:-results/clouds/ginput}
LOGD=slurm_out/ginput$([ "$OUT" = results/clouds/ginput ] || echo _$(basename "$OUT"))
mkdir -p "$OUT" $LOGD
DATES=$(tail -n +2 "$SND" | cut -d, -f1 | sort -u)
echo "$DATES" | xargs -P ${NPAR:-4} -I{} sh -c "[ -s $OUT/ginput_\$(echo {} | tr -d -).nc ] && exit 0; $G -u scripts/clouds/ginput_priors.py --date {} --soundings $SND --out $OUT > $LOGD/{}.log 2>&1 && echo OK {} || echo FAILED {}"
ls $OUT/ginput_2*.nc | wc -l
