#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:1
#SBATCH --mem=50G
#SBATCH --cpus-per-task=8
#SBATCH -t 1:00:00
#SBATCH --job-name=sup_baseline
#SBATCH --output=logs/supervised_baseline_%j.out
#SBATCH --error=logs/supervised_baseline_%j.err

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

echo "Starting Supervised ResNet-18 Baseline-"

python src/supervised_baseline.py \
    --epochs 100 \
    --batch_size 256 \
    --fp16
