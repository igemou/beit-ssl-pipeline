#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
#SBATCH --job-name=Depth_Analysis
#SBATCH --output=logs/Depth_Analysis_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

for d in 4 8 12; do
  python src/linear_probe.py \
    --ckpt_path exp4_dvae_best.ckpt \
    --num_layers $d \
    --batch_size 128 --fp16
done
