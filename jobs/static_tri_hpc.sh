#!/bin/bash
#SBATCH --job-name=static_tri
#SBATCH --partition=cpu-3g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=34
#SBATCH --time=2-00:00
#SBATCH --output=/path/to/project/static_pushover_hpc/cout_tri_%j.txt
#SBATCH --error=/path/to/project/static_pushover_hpc/cerr_tri_%j.txt
# Inverted-triangle static labels on a Slurm cluster (tools/produce_tri.py).  Submit from the repository root:
#   sbatch jobs/static_tri_hpc.sh [test|nl|lin|all]
#   test : 3 nonlinear frames into full_ph_2_static_tri (remove nothing; inspect, then run nl)
#   nl   : nl-relabel (500) then nl-gen15 (150)
#   lin  : lin-relabel (needs full_static_1 under TRI_RAW) then lin-gen15 (200)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
H=/path/to/project/static_pushover_hpc
PY=$H/venv_ops3408/bin/python
export TRI_GEN=$PWD/DataGeneration
export TRI_RAW=/path/to/datasets/static_pushover
export TRI_GM=/path/to/datasets/static_pushover/ground_motion
MODE=${1:-nl}
case "$MODE" in
  test) $PY -u tools/produce_tri.py nl-relabel --workers 2 --limit 3 ;;
  nl)   $PY -u tools/produce_tri.py nl-relabel --workers 32 && $PY -u tools/produce_tri.py nl-gen15 --n 150 --workers 32 ;;
  lin)  $PY -u tools/produce_tri.py lin-relabel --workers 32 && $PY -u tools/produce_tri.py lin-gen15 --n 200 --workers 32 ;;
  all)  $PY -u tools/produce_tri.py lin-relabel --workers 32 && $PY -u tools/produce_tri.py lin-gen15 --n 200 --workers 32 && \
        $PY -u tools/produce_tri.py nl-relabel --workers 32 && $PY -u tools/produce_tri.py nl-gen15 --n 150 --workers 32 ;;
esac
echo "== end $?"
