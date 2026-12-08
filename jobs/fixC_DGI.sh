#!/bin/bash
#SBATCH --job-name="fixC_DGI"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00
#SBATCH --output=cout_fixC_DGI_%j.txt
#SBATCH --error=cerr_fixC_DGI_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# Deep Graph Infomax baseline (train_dgi.py) on the CORRECTED graphs: same data, encoder architecture, optimiser,
# scheduler, 300 epochs and batch size as fixC_M30 / fixC_P3; only the self-supervised objective differs.
# Submit from the repository root:  sbatch jobs/fixC_DGI.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

DATA=/path/to/datasets/graph_representation_corrected
OUT=results/pretrain_fix_corr/DGI

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  DGI -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then echo "== source commit: $(cat SOURCE_COMMIT.txt)"; fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train_dgi.py \
    --latent_dim 128 --gnn_hidden_dim 96 --decoder_hidden_dim 96 \
    --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000 \
    --train_split_ratio 0.7 0.2 0.1 --random_sample False \
    --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10 \
    --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4 \
    --position_feature True --norm True --act True \
    --ckpt_dir $OUT
status=$?
stop_mem_monitor
echo "== end $(date) status $status"
free -g

sbatch_post.sh
exit $status
