#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=gcprof
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=slurm_out/gcprof_%j.out
# GEOS-Carb vNRT profiles at random land points (pool for Sa and truth): DATES="..." sbatch ...
set -uo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
mkdir -p slurm_out/gcprof
echo $DATES | tr ' ' '\n' | xargs -P ${NPAR:-4} -I{} sh -c "$P -u scripts/clouds/geos_carb_profiles.py --date {} > slurm_out/gcprof/{}.log 2>&1 && echo OK {} || echo FAILED {}"
$P scripts/clouds/geos_carb_profiles.py --pool-csv
