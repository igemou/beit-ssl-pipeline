#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:4
#SBATCH --mem=100G
#SBATCH --cpus-per-task=12
#SBATCH --ntasks-per-node=4
#SBATCH -t 48:00:00
#SBATCH --job-name=BEiT_Ablation_dVAE
#SBATCH --output=logs/BEiT_Ablation_dVAE_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

# Exp 1: Baseline, Batch 4*64
srun --cpu-bind=none python src/pretrain.py \
  --devices 4 --batch_size 64 --epochs_pretrain 200 --fp16 \
  --num_workers 8 \
  --tokenizer_type dvae \
  --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
  --codebook_path codebook_dvae.npy \
  --label_dir data/galaxy10_labels_dvae \
  --ckpt_out exp1_dvae_val.ckpt

# Exp 2: Baseline, Batch 4*128
srun --cpu-bind=none python src/pretrain.py \
  --devices 4 --batch_size 128 --epochs_pretrain 200 --fp16 \
  --num_workers 8 \
  --tokenizer_type dvae \
  --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
  --codebook_path codebook_dvae.npy \
  --label_dir data/galaxy10_labels_dvae \
  --ckpt_out exp2_dvae_val.ckpt

# Exp 3: + Cosine LR Scheduler
srun --cpu-bind=none python src/pretrain.py \
  --devices 4 --batch_size 128 --epochs_pretrain 200 --fp16 \
  --use_scheduler --num_workers 8 \
  --tokenizer_type dvae \
  --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
  --codebook_path codebook_dvae.npy \
  --label_dir data/galaxy10_labels_dvae \
  --ckpt_out exp3_dvae_scheduler.ckpt

# Exp 4: Long Run (Best)
srun --cpu-bind=none python src/pretrain.py \
  --devices 4 --batch_size 128 --epochs_pretrain 400 --fp16 \
  --use_scheduler --num_workers 8 \
  --tokenizer_type dvae \
  --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
  --codebook_path codebook_dvae.npy \
  --label_dir data/galaxy10_labels_dvae \
  --ckpt_out exp4_dvae_best.ckpt

# Exp 5a: Mask Ratio 0.2
srun --cpu-bind=none python src/pretrain.py \
    --devices 4 --batch_size 128 --epochs_pretrain 200 --fp16 \
    --use_scheduler --num_workers 8 \
    --mask_ratio 0.2 \
    --tokenizer_type dvae \
    --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
    --codebook_path codebook_dvae.npy \
    --label_dir data/galaxy10_labels_dvae \
    --ckpt_out exp5_dvae_mask02.ckpt

# Exp 5b: Mask Ratio 0.6
srun --cpu-bind=none python src/pretrain.py \
    --devices 4 --batch_size 128 --epochs_pretrain 200 --fp16 \
    --use_scheduler --num_workers 8 \
    --mask_ratio 0.6 \
    --tokenizer_type dvae \
    --tokenizer_ckpt dvae_galaxy_tokenizer.ckpt \
    --codebook_path codebook_dvae.npy \
    --label_dir data/galaxy10_labels_dvae \
    --ckpt_out exp5_dvae_mask06.ckpt

echo "--- dVAE PRE-TRAINING EXPERIMENTS COMPLETE ---"

# 0.2 0.4 (exp3) 0.6