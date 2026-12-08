#!/bin/bash
#SBATCH --job-name="d0"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --output=cout_d0_%A_%a.txt
#SBATCH --error=cerr_d0_%A_%a.txt
#SBATCH --chdir=.
###SBATCH --test-only

# D0 downstream runs (run_d0.py). One array task = one non-comment line of the job list:
#   task  variant  config  encoder  labels  split  n_train  lrs  seeds
# encoder: a pretraining run folder, a glob whose last match is used (e.g. .../M70/full/*), or none.
# lrs / seeds: comma-separated. Finished runs are skipped, so a failed task can be resubmitted.
#
# Submit (list = jobs/d0_lists/<name>.txt, N = number of non-comment lines):
#   sbatch --array=0-$((N-1))%3 --export=ALL,D0_LIST=jobs/d0_lists/period_accept.txt jobs/d0_downstream.sh
# At most 3 array tasks at once (%3) keeps the other V100s free for pretraining.

sbatch_pre.sh 2>/dev/null

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

# downstream data (layout written by tools/d0_package_data.py; read-only)
D0_DATA=${D0_DATA:-/path/to/datasets/d0_downstream}
export D0_GRAPH_ROOT=$D0_DATA/original
export D0_CORRECTED_ROOT=$D0_DATA/corrected
export D0_REBAR_ROOT=$D0_DATA/p1b_rebar
# 15-story OOD test set, read only when a line passes "--ood15f true" (natural period)
export D0_OOD15F_ROOT=${D0_OOD15F_ROOT:-/path/to/datasets/d0_ood_15F}
OUT=${D0_OUT:-results_d0}
# pretraining results root, usable as $R in the encoder column of a job list
export R=${R:-/path/to/project}

LIST=${D0_LIST:?set D0_LIST=jobs/d0_lists/<name>.txt}
LINE=$(grep -v '^[[:space:]]*#' "$LIST" | grep -v '^[[:space:]]*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$LINE" ]; then
    echo "no line $SLURM_ARRAY_TASK_ID in $LIST" >&2
    exit 1
fi
# optional 10th field onwards: extra run_d0.py flags, e.g. "--freeze_encoder true --hidden_dims 0"
read -r TASK VARIANT CONFIG ENC LABELS SPLIT NTRAIN LRS SEEDS EXTRA <<< "$LINE"
if [ "$ENC" != "none" ]; then
    ENC=$(eval ls -d $ENC 2>/dev/null | tail -1)
    ENC=${ENC%/}
    if [ -z "$ENC" ] || [ ! -f "$ENC/model.pt" ]; then
        echo "encoder not found for line: $LINE" >&2
        exit 1
    fi
fi

echo "== start $(date)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  $LINE"
echo "== encoder: $ENC"
if [ -f SOURCE_COMMIT.txt ]; then echo "== source commit: $(cat SOURCE_COMMIT.txt)"; fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
python -u run_d0.py --task "$TASK" --variant "$VARIANT" --config "$CONFIG" --encoder "$ENC" --labels "$LABELS" \
    --split "$SPLIT" --n_train "$NTRAIN" --lrs ${LRS//,/ } --seeds ${SEEDS//,/ } --out_root "$OUT" $EXTRA
status=$?
echo "== end $(date) status $status"

sbatch_post.sh 2>/dev/null
exit $status
