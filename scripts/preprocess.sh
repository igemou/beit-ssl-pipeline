#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:4          
#SBATCH --mem=200G
#SBATCH --cpus-per-task=12
#SBATCH -t 12:00:00            
#SBATCH --job-name=preprocess
#SBATCH --output=logs/preprocess_%j.out
#SBATCH --error=logs/preprocess_%j.err

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

echo "Assigned GPUs: $CUDA_VISIBLE_DEVICES"
nvidia-smi

python src/preprocess_data.py \
    --tokenizer_type mae_custom \
    --tokenizer_ckpt mae_galaxy_encoder_300.ckpt \
    --codebook_path codebook_mae_300.npy \
    --save_dir data/galaxy10_labels_mae_300 \
    --batch_size 64 \
    --num_workers 8 

python src/preprocess_data.py \
    --tokenizer_type dvae \
    --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
    --codebook_path codebook_dvae.npy \
    --save_dir data/galaxy10_labels_dvae \
    --batch_size 64 \
    --num_workers 8
