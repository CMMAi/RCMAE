#!/bin/bash
#SBATCH --job-name="dyn"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --output=cout_d0_%A_%a.txt
#SBATCH --error=cerr_d0_%A_%a.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Dynamic (NRHA) downstream runs (run_dyn.py). One array task = one non-comment line of the job list:
#   config  encoder  n_train  split  lrs  seeds  [extra run_dyn.py flags]
# encoder: a pretraining run folder, a glob whose last match is used, or none. split: name under splits/dynamic/.
# Log names and the "== end ... status" line follow jobs/d0_downstream.sh.
#   sbatch --array=0-$((N-1))%1 --export=ALL,D0_LIST=jobs/dyn_lists/<name>.txt,D0_OUT=results_dyn jobs/dyn_downstream.sh

sbatch_pre.sh 2>/dev/null

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=2

DYN_ROOT=${DYN_ROOT:-/path/to/datasets/d0_dynamic}
OUT=${D0_OUT:-results_dyn}
export R=${R:-/path/to/project}

LIST=${D0_LIST:?set D0_LIST=jobs/dyn_lists/<name>.txt}
LINE=$(grep -v '^[[:space:]]*#' "$LIST" | grep -v '^[[:space:]]*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$LINE" ]; then
    echo "no line $SLURM_ARRAY_TASK_ID in $LIST" >&2
    exit 1
fi
read -r CONFIG ENC NTRAIN SPLIT LRS SEEDS EXTRA <<< "$LINE"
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
free -g | head -2
python -u run_dyn.py --data_root "$DYN_ROOT" --split "splits/dynamic/$SPLIT.json" --encoder "$ENC" --config "$CONFIG" \
    --n_train "$NTRAIN" --lrs "$LRS" --seeds "$SEEDS" --epochs 300 --early_stop 30 --out "$OUT" $EXTRA
status=$?
echo "== end $(date) status $status"

sbatch_post.sh 2>/dev/null
exit $status
