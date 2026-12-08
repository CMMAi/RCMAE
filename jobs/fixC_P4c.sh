#!/bin/bash
#SBATCH --job-name="fixC_P4c"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --output=cout_fixC_P4c_%j.txt
#SBATCH --error=cerr_fixC_P4c_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# P4c: OOD hold-out pretraining on the CORRECTED graphs, fixed code
# (masking=fixed). --holdout xspan1000 drops every frame with X-direction span 1000 cm (extrapolation in span, 600/800/1000 cm)
# from the 50,000 pretraining frames before normalisation and the train / valid / test split
# (Utils/holdout.py). Downstream, the same frames are kept out of train / val and form the OOD test
# set (run_d0.py --holdout xspan1000).
# Everything else as jobs/pretrain_fix_masking_sweep_corrected.sh (latent 128, hidden 96).
# Submit from the repository root:  sbatch jobs/fixC_P4c.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

# MASK_RATE: placeholder 0.7. Set it to m* (the mask rate chosen on downstream validation) once known,
# e.g.  MASK_RATE=0.5 sbatch jobs/fixC_P4c.sh
MASK_RATE=${MASK_RATE:-0.7}
HOLDOUT=xspan1000

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected  # corrected graphs
OUT=results/pretrain_fix_corr/P4c

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  holdout=$HOLDOUT  mask_rate=$MASK_RATE  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py     --holdout $HOLDOUT     --masking fixed --mask_rate $MASK_RATE     --latent_dim 128 --gnn_hidden_dim 96 --decoder_hidden_dim 96     --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000     --train_split_ratio 0.7 0.2 0.1 --random_sample False     --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10     --noise_rate 0.1 --loss_function MSE     --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4     --position_feature True --norm True --act True --post_analysis True     --ckpt_dir $OUT
stop_mem_monitor
echo "== end $(date)"
free -g

sbatch_post.sh
