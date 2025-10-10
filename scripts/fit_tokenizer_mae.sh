#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:4
#SBATCH --mem=100G
#SBATCH --cpus-per-task=12
#SBATCH -t 3:00:00
#SBATCH --job-name=fit_tokenizer_mae
#SBATCH --output=logs/fit_tokenizer_mae_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

python src/fit_tokenizer_mae.py \
    --data_dir data/galaxy10/train \
    --custom_encoder_path mae_galaxy_encoder_300.ckpt \
    --batch_size 128 \
    --num_workers 16 \
    --out_file codebook_mae_300.npy

