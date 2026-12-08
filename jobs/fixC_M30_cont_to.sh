#!/bin/bash
#SBATCH --job-name="fixC_M30x"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00
#SBATCH --output=cout_fixC_M30x_%j.txt
#SBATCH --error=cerr_fixC_M30x_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Continued pretraining of fixC_M30 in stages (same recipe as jobs/fixC_M30_cont.sh), each stage resuming from
# the best checkpoint (model, optimizer, scheduler, epoch) of the previous stage's run folder:
#   PREV_OUT  = output folder of the previous stage (its newest run folder under full/ is resumed)
#   TARGET    = last epoch of this stage (--epoch_num)
# Output: results/pretrain_fix_corr/M30_cont${TARGET}. Stages are chained with --dependency=afterok, e.g.
#   j=$(sbatch --parsable --export=ALL,PREV_OUT=results/pretrain_fix_corr/M30_cont600,TARGET=1000 jobs/fixC_M30_cont_to.sh)
#   j=$(sbatch --parsable --dependency=afterok:$j --export=ALL,PREV_OUT=results/pretrain_fix_corr/M30_cont1000,TARGET=1500 jobs/fixC_M30_cont_to.sh)
# Submit from the repository root.

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

PREV_OUT=${PREV_OUT:?set PREV_OUT=<previous stage output folder>}
TARGET=${TARGET:?set TARGET=<last epoch of this stage>}
CKPT=$(ls -d "$(pwd)/$PREV_OUT"/full/*/ 2>/dev/null | tail -1)
CKPT=${CKPT%/}
if [ -z "$CKPT" ] || [ ! -f "$CKPT/model.pt" ]; then
    echo "no checkpoint under $PREV_OUT/full" >&2
    exit 1
fi
MASK_RATE=0.3
LATENT=128

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation_corrected
OUT=results/pretrain_fix_corr/M30_cont${TARGET}

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  resume=$CKPT  target epoch=$TARGET  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py     --pretrain $CKPT --masking fixed --mask_rate $MASK_RATE     --latent_dim $LATENT --gnn_hidden_dim 96 --decoder_hidden_dim 96     --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000     --train_split_ratio 0.7 0.2 0.1 --random_sample False     --epoch_num $TARGET --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10     --noise_rate 0.1 --loss_function MSE     --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4     --position_feature True --norm True --act True --post_analysis True     --ckpt_dir $OUT
status=$?
stop_mem_monitor
echo "== end $(date) status $status"
free -g

sbatch_post.sh
exit $status
