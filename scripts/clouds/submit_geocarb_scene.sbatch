#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=gcscene
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/gcscene_%j.out
# Scene conditions (albedo, aerosol, H2O, CO2/CH4/CO) on every hourly P(clear) day (geocarb_hourly_scene.py), 6 days
# at a time. Existing outputs are skipped.
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
export OMP_NUM_THREADS=1
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
mkdir -p slurm_out/gcscene
for d in $(cat results/clouds/geocarb_hourly_dates.txt); do
  [ -f results/clouds/geocarb_scene/scene_$d.nc ] && [ -z "${ARGS:-}" ] && continue
  echo $d
done | xargs -P 6 -I{} sh -c "$P -u scripts/clouds/geocarb_hourly_scene.py --date {} ${ARGS:-} > slurm_out/gcscene/{}.log 2>&1 || echo FAILED {}"
echo "$(date +%T) done; $(ls results/clouds/geocarb_scene/scene_20??-??-??.nc | wc -l) files"
