#!/bin/bash
#SBATCH --job-name=melting3D_F
#SBATCH --partition=kshcnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=25
#SBATCH --time=14-00:00:00
#SBATCH --output=melting3D_F_%j.out

set -e

module purge
module load mpi/intelmpi/2017.4.239
module load compiler/intel/2017.5.239

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "${SLURM_SUBMIT_DIR}"

echo "========================================"
echo "Job ID    : $SLURM_JOB_ID"
echo "Node      : $SLURMD_NODENAME"
echo "Tasks     : $SLURM_NTASKS"
echo "Start time: $(date)"
echo "mpif90    : $(command -v mpif90 || echo NOT_FOUND)"
echo "mpirun    : $(command -v mpirun || echo NOT_FOUND)"
echo "========================================"

make clean
make libraries
make

echo "========================================"
echo "Compilation completed."
echo "Starting PFMICE with 1 MPI rank..."
echo "========================================"

mpirun -np 25 ./PFMICE > log_np25>&1

echo "========================================"
echo "Finished time: $(date)"
echo "Finished job."
echo "========================================"
