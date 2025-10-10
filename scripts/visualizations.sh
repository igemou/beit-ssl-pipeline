#!/bin/bash
#SBATCH -p rsingh47-gcondo
#SBATCH --gres=gpu:4
#SBATCH --mem=100G
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=4
#SBATCH -t 48:00:00
#SBATCH --job-name=Visualizations
#SBATCH --output=logs/Visualizations_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

# python src/aug_visualization.py
# python src/tsne_visualization.py --ckpt_path exp4_dvae_best.ckpt

# python src/tsne_layers.py \
#     --ckpt_path exp4_dvae_best.ckpt \
#     --layers 4 8 12 \
#     --batch_size 128

python src/reconstruction.py

