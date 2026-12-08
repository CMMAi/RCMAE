#!/bin/bash
#SBATCH --job-name="d0_ridge3"
#SBATCH --partition=cpu-3g
#SBATCH --ntasks=8
#SBATCH --time=2-00:00
#SBATCH --output=cout_d0_ridge3_%A_%a.txt
#SBATCH --error=cerr_d0_ridge3_%A_%a.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Closed-form ridge probe (tools/d0_ridge_probe.py) on the current encoders, CPU only, with the
# inverted-triangle static labels (--static_labels tri) and the period task on the same footing.
# One array task = one D0 task:  0 natural_period   1 static_linear (tri)   2 static_nonlinear (tri)
#   sbatch --array=0-2 jobs/d0_ridge_probe_tri.sh
# Data: period -> d0_downstream, static -> d0_downstream_static_tri (set per array task).
# Alpha grid 1e-10 ... 1e4 (half-decade steps); n values: the tool defaults (static_nonlinear tri:
# 350 is capped at its 296-frame train pool). Rows already in $OUT/<task>/probe.csv are skipped.

sbatch_pre.sh 2>/dev/null

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

DS=/path/to/datasets
TASKS=(natural_period static_linear static_nonlinear)
TASK=${TASKS[${SLURM_ARRAY_TASK_ID:-0}]}
if [ "$TASK" = natural_period ]; then
    D0_DATA=$DS/d0_downstream; LABELS=()
else
    D0_DATA=$DS/d0_downstream_static_tri; LABELS=(--static_labels tri)
fi
export D0_GRAPH_ROOT=$D0_DATA/original
export D0_CORRECTED_ROOT=$D0_DATA/corrected
export D0_REBAR_ROOT=$D0_DATA/p1b_rebar
OUT=${D0_PROBE_OUT:-results_d0_probe_tri}
R=${R:-/path/to/project}
ALPHAS=$(python -c "print(' '.join('%.6g' % 10 ** (k / 2) for k in range(-20, 9)))")

ENC=(
    --encoder "fixC_M30=corrected=$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M30/full/*"
    --encoder "fixC_P3=corrected=$R/RCMAE_bugfix_v2/results/pretrain_fix_corr/P3/full/*"
    --encoder "fix_P1b=p1b=$R/RCMAE_bugfix_v2/results/pretrain_fix_p1b/full/*"
    --encoder "paper_M70=original=$R/paper_encoders/mask70"
)

echo "== start $(date)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  task $TASK  data $D0_DATA"
if [ -f SOURCE_COMMIT.txt ]; then echo "== source commit: $(cat SOURCE_COMMIT.txt)"; fi
python -u tools/d0_ridge_probe.py --task "$TASK" "${LABELS[@]}" "${ENC[@]}" --random_seeds 0 1 2 3 4 \
    --random_variants original corrected p1b --device cpu --out_root "$OUT" --alphas $ALPHAS
status=$?
echo "== end $(date) status $status"

sbatch_post.sh 2>/dev/null
exit $status
