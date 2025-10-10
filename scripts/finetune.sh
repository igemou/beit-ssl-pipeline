#!/bin/bash
#SBATCH -p 3090-gcondo
#SBATCH --gres=gpu:5
#SBATCH --mem=100G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=5
#SBATCH -t 24:00:00
#SBATCH --job-name=Finetune
#SBATCH --output=logs/Finetune_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

python src/finetune.py --ckpt_path exp1_dvae_val.ckpt --batch_size 64 --fp16 --epochs_finetune 25
python src/finetune.py --ckpt_path exp2_mae_val.ckpt --batch_size 64 --fp16 --epochs_finetune 25
