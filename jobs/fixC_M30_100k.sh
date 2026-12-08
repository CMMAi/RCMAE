#!/bin/bash
#SBATCH --job-name="fixC_M30_100k"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=2-12:00
#SBATCH --output=cout_fixC_M30_100k_%j.txt
#SBATCH --error=cerr_fixC_M30_100k_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Pretraining-data scaling, 100,000 frames: fixC_M30 recipe (m* = 0.3, latent 128, hidden 96, corrected graphs,
# fixed masking, 300 epochs) on full (10,000) + full_2 (40,000) + full_3 model1-50000 (corrected graphs built with
# the corrected generator; design fingerprints: no duplicates, no overlap with full / full_2 or any downstream pool;
# same 11-14 F design-space distribution). Needs the in-place normalisation: ~20 GB RSS on a 30 GB node.
# Submit from the repository root:  sbatch jobs/fixC_M30_100k.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

MASK_RATE=0.3
LATENT=128
# full, full_2 are symlinks to graph_representation_corrected/; full_3 holds the 50,000 new frames
DATA=/path/to/datasets/graph_representation_corrected_100k
OUT=results/pretrain_fix_corr/M30_data100000

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  data_num=100000  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py     --masking fixed --mask_rate $MASK_RATE     --latent_dim $LATENT --gnn_hidden_dim 96 --decoder_hidden_dim 96     --data_root $DATA --dataset_name full --other_datasets full_2 full_3 --data_num 100000     --train_split_ratio 0.7 0.2 0.1 --random_sample False     --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10     --noise_rate 0.1 --loss_function MSE     --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4     --position_feature True --norm True --act True --post_analysis True     --ckpt_dir $OUT
status=$?
stop_mem_monitor
echo "== end $(date) status $status"
free -g

sbatch_post.sh
exit $status
