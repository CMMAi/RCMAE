#!/bin/bash
#SBATCH --job-name="fixC_P2"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --output=cout_fixC_P2_%j.txt
#SBATCH --error=cerr_fixC_P2_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# P2: latent-dimension sweep with the hidden size held fixed (96) on the
# CORRECTED graphs, fixed code (masking=fixed), at the mask rate m* chosen on downstream validation.
# Earlier the hidden size changed together with the latent size; here only --latent_dim changes.
# latent 128 at m* is the existing fixC masking-sweep encoder, so only 16 / 32 / 64 run here.
# Submit from the repository root, e.g.:  LATENT=16 MASK_RATE=0.8 sbatch jobs/fixC_P2.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

MASK_RATE=${MASK_RATE:?set MASK_RATE to m* (chosen on downstream validation)}
LATENT=${LATENT:?set LATENT (16, 32 or 64)}

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected  # corrected graphs
OUT=results/pretrain_fix_corr/P2_L${LATENT}_M${MASK_RATE}

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  latent=$LATENT  mask_rate=$MASK_RATE  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py     --masking fixed --mask_rate $MASK_RATE     --latent_dim $LATENT --gnn_hidden_dim 96 --decoder_hidden_dim 96     --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000     --train_split_ratio 0.7 0.2 0.1 --random_sample False     --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10     --noise_rate 0.1 --loss_function MSE     --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4     --position_feature True --norm True --act True --post_analysis True     --ckpt_dir $OUT
stop_mem_monitor
echo "== end $(date)"
free -g

sbatch_post.sh
