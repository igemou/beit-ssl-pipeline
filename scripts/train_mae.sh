#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:4
#SBATCH --mem=100G
#SBATCH --cpus-per-task=12
#SBATCH -t 48:00:00 
#SBATCH --job-name=train_mae
#SBATCH --output=logs/train_mae_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

srun --cpu-bind=none python src/train_mae_tokenizer.py \
    --devices 4 \
    --batch_size 256 \
    --num_workers 16 \
    --epochs 300 \
    --out_file mae_galaxy_encoder_300.ckpt

echo "--- MAE Training Finished ---"