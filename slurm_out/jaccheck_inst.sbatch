#!/bin/bash
#SBATCH -p atmos -A ltmurray_lab --cpus-per-task=8 --mem=48G --time=1:00:00 -J jaccheck_inst -o slurm_out/jaccheck_inst_%j.out
cd /scratch/scrowel3_lab/geocarb_simulator
export PYTHONPATH=/scratch/scrowel3_lab/geocarb_simulator:/scratch/scrowel3_lab/gert OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHM_NAME="/dev/shm/geocarb_L_${SLURM_JOB_ID}_0"; trap 'rm -f "${SHM_NAME}"*' EXIT
P=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
echo "=== nominal instrument point"
$P -u scripts/check_multiband_jacobian.py --fpas 0,1,2,3 --rows 0:488-488,1:488-488,2:484-484,3:485-485 --free co2_ppm,p_surface_hpa,albedo --prior-fields realistic --anchor-workers 8 --dispersion-order 2 --ils-scale --zero-offset
echo "=== perturbed instrument point"
$P -u scripts/check_multiband_jacobian.py --fpas 0,1,2,3 --rows 0:488-488,1:488-488,2:484-484,3:485-485 --free co2_ppm,p_surface_hpa,albedo --prior-fields realistic --anchor-workers 8 --dispersion-order 2 --ils-scale --zero-offset --inst-point disp_a0=0.05,disp_a1=-0.03,disp_a2=0.02,ils_scale=1.04,zlo=0.004
