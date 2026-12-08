#!/bin/bash
#SBATCH -p atmos -A ltmurray_lab --cpus-per-task=8 --mem=48G --time=1:30:00 -J jaccheck_stray -o slurm_out/jaccheck_stray_%j.out
cd /scratch/scrowel3_lab/geocarb_simulator
export PYTHONPATH=/scratch/scrowel3_lab/geocarb_simulator:/scratch/scrowel3_lab/gert:/scratch/scrowel3_lab/geocarb_simulator/scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHM_NAME="/dev/shm/geocarb_L_${SLURM_JOB_ID}_0"; trap 'rm -f "${SHM_NAME}"*' EXIT
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
R="--fpas 0,1,2,3 --rows 0:488-488,1:488-488,2:484-484,3:485-485 --free co2_ppm,p_surface_hpa,albedo --prior-fields realistic --anchor-workers 8"
S="--retrieval-stray input/stray_light/stray_light_fpa0.yml --retrieval-stray-filter-px 400 --stray-amp --dispersion-order 1 --ils-scale --zero-offset"
echo "=== stray model, amplitude at prior (1)"
$P -u scripts/check_multiband_jacobian.py $R $S
echo "=== stray model, perturbed point"
$P -u scripts/check_multiband_jacobian.py $R $S --inst-point stray_amp=1.4,disp_a0=0.03,ils_scale=1.02,zlo=0.004
