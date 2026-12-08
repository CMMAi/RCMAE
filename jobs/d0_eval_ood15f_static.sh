#!/bin/bash
#SBATCH --job-name="d0ood15s"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=0-04:00
#SBATCH --output=cout_d0ood15s_%A_%a.txt
#SBATCH --error=cerr_d0ood15s_%A_%a.txt
#SBATCH --chdir=.
###SBATCH --test-only

# 15-story OOD test (evaluation only) of FINISHED static D0 runs with --static_labels tri, from their
# saved checkpoints (tools/d0_eval_ood15f_static.py; no retraining, record files are never modified).
# One array task = one non-comment line of the list: a glob of run records relative to $D0_OUT.
# Results: $D0_OOD15F_OUT/<same relative path>.json; already evaluated records are skipped.
# Data: the tri package (D0_DATA, default d0_downstream_static_tri) holds the pools and the 15-story sets.
#
# Submit (N = number of non-comment lines):
#   sbatch --array=0-$((N-1))%3 --export=ALL,D0_LIST=jobs/d0_lists/static_tri_ood15f_eval.txt jobs/d0_eval_ood15f_static.sh

sbatch_pre.sh 2>/dev/null

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

# tri package: pools (in-distribution test re-check) and the 15-story static sets; read-only
D0_DATA=${D0_DATA:-/path/to/datasets/d0_downstream_static_tri}
export D0_GRAPH_ROOT=$D0_DATA/original
export D0_CORRECTED_ROOT=$D0_DATA/corrected
export D0_REBAR_ROOT=$D0_DATA/p1b_rebar
OUT=${D0_OUT:-results_d0}
OOD_OUT=${D0_OOD15F_OUT:-results_d0_ood15f_static}

LIST=${D0_LIST:?set D0_LIST=jobs/d0_lists/<name>.txt}
LINE=$(grep -v '^[[:space:]]*#' "$LIST" | grep -v '^[[:space:]]*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$LINE" ]; then
    echo "no line $SLURM_ARRAY_TASK_ID in $LIST" >&2
    exit 1
fi
read -r GLOB EXTRA <<< "$LINE"

echo "== start $(date)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  $GLOB"
if [ -f SOURCE_COMMIT.txt ]; then echo "== source commit: $(cat SOURCE_COMMIT.txt)"; fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
python -u tools/d0_eval_ood15f_static.py --root "$OUT" --glob "$GLOB" --out_root "$OOD_OUT" $EXTRA
status=$?
echo "== end $(date) status $status"

sbatch_post.sh 2>/dev/null
exit $status
