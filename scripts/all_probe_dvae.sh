#!/bin/bash
#SBATCH -p rsingh47-gcondo
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH -t 24:00:00
#SBATCH --job-name=BEiT_Evaluation_dVAE
#SBATCH --output=logs/BEiT_Evaluation_dVAE_%j.out

module load cuda/11.8
source /oscar/home/igemou/beit-ssl-pipeline/.beit/bin/activate

python src/linear_probe.py --ckpt_path exp1_dvae.ckpt --batch_size 512 --fp16
python src/linear_probe.py --ckpt_path exp2_dvae.ckpt --batch_size 512 --fp16
python src/linear_probe.py --ckpt_path exp3_dvae_scheduler.ckpt --batch_size 512 --fp16
python src/linear_probe.py --ckpt_path exp4_dvae_best.ckpt --batch_size 512 --fp16
python src/linear_probe.py --ckpt_path exp5_dvae_mask02.ckpt --batch_size 512 --fp16
python src/linear_probe.py --ckpt_path exp5_dvae_mask06.ckpt --batch_size 512 --fp16

echo "--- ALL EVALUATIONS COMPLETE ---"