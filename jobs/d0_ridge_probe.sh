#!/bin/bash
#SBATCH --job-name="d0_ridge"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --output=cout_d0_ridge_%A_%a.txt
#SBATCH --error=cerr_d0_ridge_%A_%a.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Closed-form ridge probe of frozen encoders (tools/d0_ridge_probe.py). One array task = one D0 task:
#   0 natural_period   1 static_linear   2 static_nonlinear
# Submit (period first; the static tasks once the period table looks right):
#   sbatch --array=0 jobs/d0_ridge_probe.sh
#   sbatch --array=1-2 jobs/d0_ridge_probe.sh
# Rows already in results_d0_probe/<task>/probe.csv are skipped and encoder features are cached under
# results_d0_probe/cache/, so a job can simply be resubmitted (e.g. when more corrected-data encoders
# have finished training). Encoders whose glob has no run folder with a model.pt are skipped.
# The GPU only speeds up feature extraction; the ridge fits run on the CPU.

sbatch_pre.sh 2>/dev/null

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4

D0_DATA=${D0_DATA:-/path/to/datasets/d0_downstream}
export D0_GRAPH_ROOT=$D0_DATA/original
export D0_CORRECTED_ROOT=$D0_DATA/corrected
export D0_REBAR_ROOT=$D0_DATA/p1b_rebar
OUT=${D0_PROBE_OUT:-results_d0_probe}
# optional: D0_PROBE_ALPHAS="1e-10 3.16e-10 ..." overrides the ridge alpha grid
R=${R:-/path/to/project}

TASKS=(natural_period static_linear static_nonlinear)
TASK=${TASKS[${SLURM_ARRAY_TASK_ID:-0}]}

ENC=()
for m in 10 30 50 60 70 80 90; do
    ENC+=(--encoder "paper_M$m=original=$R/paper_encoders/mask$m")
    ENC+=(--encoder "fix_M$m=original=$R/RCMAE_bugfix/results/pretrain_fix/M$m/full/*")
    ENC+=(--encoder "fixC_M$m=corrected=$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M$m/full/*")
done
# legacy-code runs on the corrected data: one config per leg_<name>_corr folder (config legC_<name>)
for d in "$R"/RCMAE_fix_corr/results/pretrain_leg/leg_*_corr; do
    [ -d "$d" ] || continue
    name=$(basename "$d"); name=${name#leg_}; name=${name%_corr}
    ENC+=(--encoder "legC_$name=corrected=$d/full/*")
done
ENC+=(--encoder "leg_P1b=p1b=$R/RCMAE_fix_p1b/results/pretrain_leg/leg_P1b/full/*")

echo "== start $(date)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  task $TASK"
if [ -f SOURCE_COMMIT.txt ]; then echo "== source commit: $(cat SOURCE_COMMIT.txt)"; fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
# random-encoder baseline (5 seeds) on every input variant of the list; topology-only rows per variant
python -u tools/d0_ridge_probe.py --task "$TASK" "${ENC[@]}" --random_seeds 0 1 2 3 4 \
    --random_variants original corrected p1b --out_root "$OUT" ${D0_PROBE_ALPHAS:+--alphas $D0_PROBE_ALPHAS}
status=$?
echo "== end $(date) status $status"

sbatch_post.sh 2>/dev/null
exit $status
