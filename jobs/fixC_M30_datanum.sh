#!/bin/bash
#SBATCH --job-name="fixC_M30n"
#SBATCH --partition=rtx2080ti
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00
#SBATCH --output=cout_fixC_M30n_%j.txt
#SBATCH --error=cerr_fixC_M30n_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Pretraining-data scaling: fixC_M30 recipe (m* = 0.3, latent 128, hidden 96, corrected graphs, fixed masking)
# on the first DATA_NUM frames of the same seeded shuffle of full + full_2 (Utils/dataset.py, seed 731), so the
# smaller sets are nested in the 50,000-frame set. EPOCHS is chosen so the number of optimiser steps matches the
# 50,000-frame / 300-epoch run (5,000 -> 3,000 epochs, 15,000 -> 1,000 epochs).
# 2080 nodes have 2 CPUs and ~15 GB RAM; the 50,000-frame run peaked at ~20 GB RSS (~0.4 GB per 1,000 frames).
# Submit from the repository root, e.g.:  DATA_NUM=5000 EPOCHS=3000 sbatch jobs/fixC_M30_datanum.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

DATA_NUM=${DATA_NUM:?set DATA_NUM (e.g. 5000 or 15000)}
EPOCHS=${EPOCHS:?set EPOCHS (same optimiser steps as 50,000 x 300)}
MASK_RATE=0.3
LATENT=128

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected
OUT=results/pretrain_fix_corr/M30_data${DATA_NUM}

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  data_num=$DATA_NUM  epochs=$EPOCHS  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py     --masking fixed --mask_rate $MASK_RATE     --latent_dim $LATENT --gnn_hidden_dim 96 --decoder_hidden_dim 96     --data_root $DATA --dataset_name full --other_datasets full_2 --data_num $DATA_NUM     --train_split_ratio 0.7 0.2 0.1 --random_sample False     --epoch_num $EPOCHS --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10     --noise_rate 0.1 --loss_function MSE     --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4     --position_feature True --norm True --act True --post_analysis True     --ckpt_dir $OUT
status=$?
stop_mem_monitor
echo "== end $(date) status $status"
free -g

sbatch_post.sh
exit $status
