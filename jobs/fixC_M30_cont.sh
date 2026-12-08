#!/bin/bash
#SBATCH --job-name="fixC_M30c"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00
#SBATCH --output=cout_fixC_M30c_%j.txt
#SBATCH --error=cerr_fixC_M30c_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Continued pretraining of fixC_M30 (m* = 0.3, latent 128, hidden 96, corrected graphs, fixed masking).
# The 300-epoch run had its best validation loss at epoch 297 and was still improving (6-14 % over the
# last 10 % of epochs), so this resumes from its checkpoint (model, optimizer, scheduler, epoch) up to
# epoch 600. --pretrain is joined onto ./Results/<dataset> with pathlib, so an absolute path is used as is.
# Submit from the repository root:  sbatch jobs/fixC_M30_cont.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

MASK_RATE=0.3
LATENT=128
CKPT=/path/to/project/RCMAE_bugfix_corr/results/pretrain_fix_corr/M30/full/2026_09_30__12_26_48__pid3144949

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected  # corrected graphs
OUT=results/pretrain_fix_corr/M30_cont600

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  resume=$CKPT  mask_rate=$MASK_RATE  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py     --pretrain $CKPT --masking fixed --mask_rate $MASK_RATE     --latent_dim $LATENT --gnn_hidden_dim 96 --decoder_hidden_dim 96     --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000     --train_split_ratio 0.7 0.2 0.1 --random_sample False     --epoch_num 600 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10     --noise_rate 0.1 --loss_function MSE     --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4     --position_feature True --norm True --act True --post_analysis True     --ckpt_dir $OUT
stop_mem_monitor
echo "== end $(date)"
free -g

sbatch_post.sh
