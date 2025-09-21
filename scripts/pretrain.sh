#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:2
#SBATCH --exclude=gpu1404,gpu1405,gpu1210,gpu1211,gpu1212
#SBATCH --mem=100G
#SBATCH --cpus-per-task=12        
#SBATCH --ntasks-per-node=1       
#SBATCH -t 12:00:00
#SBATCH --export=ALL
#SBATCH --job-name=beit_ssl
#SBATCH --output=logs/beit_pretrain_%j.out
#SBATCH --error=logs/beit_pretrain_%j.err

echo "[INFO] Running on GPU $CUDA_VISIBLE_DEVICES"

source /users/igemou/beit-ssl-pipeline/.beit/bin/activate

echo "[INFO] Starting pretraining..."
python src/pretrain.py --codebook codebook.npy --ckpt_out beit_pretrained.ckpt

echo "[INFO] All jobs finished."
