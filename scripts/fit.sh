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
#SBATCH --output=logs/fit_%j.out
#SBATCH --error=logs/fit_%j.err

echo "[INFO] Running on GPU $CUDA_VISIBLE_DEVICES"

source /users/igemou/beit-ssl-pipeline/.beit/bin/activate

echo "[INFO] Starting tokenizer fitting..."
python src/fit_tokenizer.py --data_dir data/galaxy10/train --out_file codebook.npy

echo "[INFO] All jobs finished."
