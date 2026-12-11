#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=samplegas
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/samplegas_%j.out
# Attach model XCO2/XCH4 (PRODUCT, default vNRT) to the GeoCarb footprint files matching GLOB
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/sample_model_xco2.py --product "${PRODUCT:-vNRT}" \
    results/clouds/geocarb_snr/${GLOB:-footprints85W_2026-*.parquet}
