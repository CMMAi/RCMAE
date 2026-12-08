#!/bin/bash
#SBATCH --job-name="op_mt"
#SBATCH --partition=cpu-3g
#SBATCH --ntasks=8
#SBATCH --time=28-00:00
#SBATCH --output=cout_mt.txt
#SBATCH --error=cerr_mt.txt
#SBATCH --chdir=.
###SBATCH --test-only

sbatch_pre.sh

module load opt gcc mpi python/3.8.10-cpu

echo $SLURM_NTASKS
#mpirun -np $SLURM_NTASKS 
python3 main_multithread.py $SLURM_NTASKS 
# mpirun python3 test.py $SLURM_NTASKS


sbatch_post.sh

