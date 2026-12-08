#!/bin/bash
#SBATCH --job-name="fixC_high_mask"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00
#SBATCH --output=cout_fixC_high_mask_%j.txt
#SBATCH --error=cerr_fixC_high_mask_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# High masking ratios (M95, M99) on the CORRECTED graphs (fixed code): same data, model and budget as the
# masking sweep (pretrain_fix_masking_sweep_corrected.sh), which covers 0.1-0.9.
# The main encoder M99 (weights/M99_latent128) and M95 were trained with this recipe.
# Submit from the repository root, e.g.
#   sbatch --export=ALL,MASK_RATE=0.99,TAG=M99 jobs/fixC_high_mask.sh
#   sbatch --export=ALL,MASK_RATE=0.95,TAG=M95 jobs/fixC_high_mask.sh

: "${MASK_RATE:?set MASK_RATE}" "${TAG:?set TAG}"

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected
OUT=results/pretrain_fix_corr/$TAG

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  rate=$MASK_RATE -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py \
    --masking fixed --mask_rate $MASK_RATE \
    --latent_dim 128 --gnn_hidden_dim 96 --decoder_hidden_dim 96 \
    --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000 \
    --train_split_ratio 0.7 0.2 0.1 --random_sample False \
    --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10 \
    --noise_rate 0.1 --loss_function MSE \
    --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4 \
    --position_feature True --norm True --act True --post_analysis True \
    --ckpt_dir $OUT
stop_mem_monitor
echo "== end $(date)"
free -g

sbatch_post.sh
