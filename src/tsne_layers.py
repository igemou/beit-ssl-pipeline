import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.manifold import TSNE
from get_data import get_galaxy_dataloaders
from pretrain import BEiTPretrain

def extract_features(model, dataloader, layers, device="cuda", subset=3000):
    model.eval()
    all_feats = {l: [] for l in layers}
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images = images.to(device)
            outputs = model.model(
                pixel_values=images,
                return_dict=True,
                output_hidden_states=True
            )
            # collect features from the [CLS] token of chosen layers
            for l in layers:
                cls_feats = outputs.hidden_states[l][:, 0, :].cpu().numpy()
                all_feats[l].append(cls_feats)
            all_labels.append(labels.numpy())

            # stop early if we already have enough samples
            if len(all_labels) * dataloader.batch_size >= subset:
                break

    all_labels = np.concatenate(all_labels)
    for l in layers:
        all_feats[l] = np.concatenate(all_feats[l])
    return all_feats, all_labels


def plot_tsne(features, labels, layers, ckpt_name):
    sns.set(style="white", context="talk")
    n = len(layers)
    plt.figure(figsize=(5*n, 5))
    for i, l in enumerate(layers, 1):
        subset = min(len(features[l]), 2000)
        idx = np.random.choice(len(features[l]), subset, replace=False)
        tsne = TSNE(n_components=2, perplexity=40, n_iter=300)
        tsne_results = tsne.fit_transform(features[l][idx])
        plt.subplot(1, n, i)
        sns.scatterplot(
            x=tsne_results[:, 0],
            y=tsne_results[:, 1],
            hue=labels[idx],
            palette=sns.color_palette("hls", 10),
            legend=False,
            s=10,
            alpha=0.6
        )
        plt.title(f"Layer {l}", fontsize=14)
        plt.axis("off")

    plt.suptitle(f"t-SNE Across BEiT Layers ({ckpt_name})", fontsize=16, y=1.02)
    plt.tight_layout()
    out_path = f"tsne_layers_{ckpt_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[INFO] Saved t-SNE layer comparison to {out_path}")


def main(args):
    print(f"[INFO] Loading checkpoint: {args.ckpt_path}")
    model = BEiTPretrain.load_from_checkpoint(args.ckpt_path, strict=False).to("cuda")

    print("[INFO] Preparing test data...")
    _, _, _, dl_test = get_galaxy_dataloaders(
        img_size=224,
        batch_size=args.batch_size,
        num_workers=4,
        task='probing'
    )

    layers = args.layers
    print(f"[INFO] Extracting features from layers: {layers}")
    features, labels = extract_features(model, dl_test, layers)

    ckpt_name = os.path.basename(args.ckpt_path).replace(".ckpt", "")
    plot_tsne(features, labels, layers, ckpt_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--layers", nargs="+", type=int,
        default=[2, 6, 11],
        help="Indices of transformer layers to visualize (0-based)."
    )
    args = parser.parse_args()
    main(args)
