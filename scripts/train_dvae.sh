#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:1
#SBATCH --mem=50G
#SBATCH --cpus-per-task=8
#SBATCH -t 24:00:00
#SBATCH --job-name=train_dvae
#SBATCH --output=logs/train_dvae_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

python src/train_dvae.py \
    --data_dir data/galaxy10/train \
    --epochs 300 \
    --batch_size 512 \
    --lr 2e-4 \
    --num_workers 8 \
    --fp16 \
    --codebook_out codebook_dvae.npy \
    --ckpt_out dvae_galaxy_tokenizer.ckpt

echo "--- dVAE Training Complete ---"