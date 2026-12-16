#!/bin/bash
#SBATCH -J s2dom
#SBATCH -A ltmurray_lab
#SBATCH -p atmos
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o slurm_out/s2dom_%j.out
cd /gpfs/fs2/scratch/scrowel3_lab/geocarb_simulator
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python scripts/clouds/s2_scl_domain_test.py --year 2021 --n-sites 16 --workers 8
