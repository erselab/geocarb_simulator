#!/bin/bash
#SBATCH -J s2cell
#SBATCH -A ltmurray_lab
#SBATCH -p atmos
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -o slurm_out/s2cell_%A_%a.out
# Whole 1 deg cell SCL cloud-free fractions. Usage: sbatch --array=0-3%3 --export=ALL,YEAR=2022,SITES=both ...
cd /gpfs/fs2/scratch/scrowel3_lab/geocarb_simulator
N=$((SLURM_ARRAY_TASK_MAX + 1))
for pass in 1 2; do     # second pass retries failed sites (progress kept per site in the output file)
    /gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python scripts/clouds/s2_scl_domain_test.py \
        --year ${YEAR} --sites ${SITES} --part ${SLURM_ARRAY_TASK_ID} --nparts ${N} --workers 16
done
