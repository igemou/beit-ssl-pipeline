import argparse
import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from get_data import get_galaxy_dataloaders
from pretrain import BEiTPretrain
import os

def main(args):
    print(f"[INFO] Loading model from {args.ckpt_path}")
    model = BEiTPretrain.load_from_checkpoint(args.ckpt_path, strict=False)
    encoder = model.model.eval().to('cuda')

    print("[INFO] Preparing test dataloader...")
    _, _, _, dl_test = get_galaxy_dataloaders(
        img_size=224,
        batch_size=args.batch_size,
        num_workers=4,
        task='probing'
    )

    print("[INFO] Extracting features from the test set...")
    all_features, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(dl_test):
            images = images.to('cuda')
            outputs = encoder(pixel_values=images, return_dict=True, output_hidden_states=True)
            cls_features = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
            all_features.append(cls_features)
            all_labels.append(labels.numpy())

    features = np.concatenate(all_features)
    labels = np.concatenate(all_labels)

    print("[INFO] Running t-SNE... ")
    subset = min(len(features), 5000)
    idx = np.random.choice(len(features), subset, replace=False)
    tsne = TSNE(n_components=2, verbose=1, perplexity=40, n_iter=300)
    tsne_results = tsne.fit_transform(features[idx])
    labels_subset = labels[idx]

    print("[INFO] Plotting results...")
    plt.figure(figsize=(12, 10))
    sns.scatterplot(
        x=tsne_results[:, 0], y=tsne_results[:, 1],
        hue=labels_subset,
        palette=sns.color_palette("hls", 10),
        legend="full", alpha=0.6
    )
    plt.title(f't-SNE Projection of Galaxy10 Features ({os.path.basename(args.ckpt_path)})', fontsize=14)
    plt.axis('off')
    plt.savefig('tsne_visualization.png', dpi=300, bbox_inches='tight')
    print("Saved t-SNE plot to tsne_visualization.png")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=128)
    args = parser.parse_args()
    main(args)
