#!/usr/bin/env python
"""
Fit a k-means tokenizer on image patches.
Produces a codebook (centroids) used as BEiT pretraining targets.
"""

import argparse
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch


def extract_patches(images: torch.Tensor, patch_size: int = 16) -> np.ndarray:
    """Extract non-overlapping patches from images."""
    B, C, H, W = images.shape
    unfold = torch.nn.Unfold(kernel_size=patch_size, stride=patch_size)
    patches = unfold(images)  # [B, C*ps*ps, num_patches]
    patches = patches.transpose(1, 2).reshape(-1, C * patch_size * patch_size)
    return patches.cpu().numpy()


def main(args):
    tfm = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    ds = datasets.ImageFolder(args.data_dir, transform=tfm)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4)

    feats = []
    for imgs, _ in dl:
        feats.append(extract_patches(imgs, args.patch_size))
    feats = np.concatenate(feats, axis=0)

    print(f"[INFO] Running k-means on {feats.shape[0]} patches...")
    kmeans = MiniBatchKMeans(n_clusters=args.num_clusters, batch_size=10000, verbose=1)
    kmeans.fit(feats)

    np.save(args.out_file, kmeans.cluster_centers_)
    print(f"[INFO] Saved codebook with {args.num_clusters} clusters to {args.out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_file", type=str, default="codebook.npy")
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--num_clusters", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    main(args)
