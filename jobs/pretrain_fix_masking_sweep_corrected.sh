#!/bin/bash
#SBATCH --job-name="fixC_M"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --array=0-6%4
#SBATCH --output=cout_fixC_M_%A_%a.txt
#SBATCH --error=cerr_fixC_M_%A_%a.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Masking-ratio sweep of the fixed pretraining on the CORRECTED graphs (masking=fixed, bugs B/C/C2 fixed).
# One array task per mask rate; at most 4 tasks run at once so 3 V100s stay free.
# Latent dimension is fixed at 128 here; the latent sweep is jobs/fixC_P2.sh.

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

RATES=(0.1 0.3 0.5 0.6 0.7 0.8 0.9)
RATE=${RATES[$SLURM_ARRAY_TASK_ID]}
if [ -z "$RATE" ]; then
    echo "no mask rate for SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi
TAG=M$(printf %02d "$(awk -v r="$RATE" 'BEGIN { printf "%d", r * 100 + 0.5 }')")

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected  # corrected graphs

echo "== start $(date)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  mask_rate=$RATE  -> results/pretrain_fix_corr/$TAG"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p results/pretrain_fix_corr/$TAG
start_mem_monitor results/pretrain_fix_corr/$TAG/mem_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log
python train.py \
    --masking fixed --mask_rate $RATE \
    --latent_dim 128 --gnn_hidden_dim 96 --decoder_hidden_dim 96 \
    --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000 \
    --train_split_ratio 0.7 0.2 0.1 --random_sample False \
    --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10 \
    --noise_rate 0.1 --loss_function MSE \
    --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4 \
    --position_feature True --norm True --act True --post_analysis True \
    --ckpt_dir results/pretrain_fix_corr/$TAG
stop_mem_monitor
echo "== end $(date)"
free -g

sbatch_post.sh
