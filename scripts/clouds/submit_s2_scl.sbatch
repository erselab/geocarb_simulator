#!/bin/bash
#SBATCH -J s2scl
#SBATCH -A ltmurray_lab
#SBATCH -p atmos
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 6:00:00
#SBATCH -o slurm_out/s2scl_%j.out
# Usage: sbatch --export=ALL,YEAR=2021,SITES=s2forest scripts/clouds/submit_s2_scl.sbatch
#        sbatch --export=ALL,YEAR=2022,SITES=both     scripts/clouds/submit_s2_scl.sbatch
cd /gpfs/fs2/scratch/scrowel3_lab/geocarb_simulator
# progress is kept in the .part file; up to 3 passes retry sites whose STAC search failed
for pass in 1 2 3; do
    [ -f results/clouds/s2_scl/s2_scl_${SITES}_${YEAR}.csv ] && break
    /gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python scripts/clouds/s2_scl_cloudfree.py \
        --year ${YEAR} --sites ${SITES} --workers 12
done
