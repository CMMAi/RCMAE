#!/bin/bash
#SBATCH --job-name="fix_P1b"
#SBATCH --partition=v100-32g
#SBATCH --ntasks=4
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00
#SBATCH --output=cout_fix_P1b_%j.txt
#SBATCH --error=cerr_fix_P1b_%j.txt
#SBATCH --chdir=.
###SBATCH --test-only

# P1b with the FIXED pretraining (masking=fixed, bugs B/C/C2 fixed):
# hinge / backbone capacity features removed (node 73 -> 31, edge 11 -> 4) and the reinforcement
# ratios rho_col, rho_top, rho_bot appended from per-frame sidecars (node 31 -> 49, edge 4 -> 7).
# latent 128, mask 0.7, gnn/decoder hidden 96, 50,000 frames.
# Original graphs: P1b drops every capacity column, so the original and the corrected graphs give
# identical P1b inputs. The sidecars must be on the cluster at $REBAR before submitting.
# Submit from the repository root:  sbatch jobs/fix_P1b.sh

sbatch_pre.sh

source $HOME/anaconda3/etc/profile.d/conda.sh
conda activate myenv3.10
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
source jobs/mem_monitor.sh

# pretraining frames (read-only): full (10,000) + full_2 (40,000)
DATA=/path/to/datasets/graph_representation
# reinforcement-ratio sidecars (read-only): <REBAR>/<dataset>/<modelN>/rebar.pt
REBAR=/path/to/datasets/graph_representation_p1b_rebar
OUT=results/pretrain_fix_p1b

echo "== start $(date)  $(hostname)  job ${SLURM_JOB_ID}  -> $OUT"
if [ -f SOURCE_COMMIT.txt ]; then
    echo "== source commit: $(cat SOURCE_COMMIT.txt)"
else
    echo "== source commit: SOURCE_COMMIT.txt not found"
fi
free -g
mkdir -p $OUT
start_mem_monitor $OUT/mem_${SLURM_JOB_ID}.log
python train.py \
    --masking fixed --mask_rate 0.7 \
    --latent_dim 128 --gnn_hidden_dim 96 --decoder_hidden_dim 96 \
    --data_root $DATA --dataset_name full --other_datasets full_2 --data_num 50000 \
    --train_split_ratio 0.7 0.2 0.1 --random_sample False \
    --epoch_num 300 --batch_size 16 --lr 0.001 --sch_factor 0.5 --patience 10 \
    --noise_rate 0.1 --loss_function MSE \
    --gnn_num_layers 2 --decoder_layers 2 --decoder_type GAT --head_num 4 --_decoder_head_num 4 \
    --position_feature True --norm True --act True --post_analysis True \
    --drop_capacity_features True \
    --add_rebar_features True --rebar_root $REBAR \
    --ckpt_dir $OUT
stop_mem_monitor
echo "== end $(date)"
free -g

sbatch_post.sh
