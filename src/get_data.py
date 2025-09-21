"""
Galaxy10 dataset loader with k-means patch token labels for BEiT pretraining.
"""

import torch
import numpy as np
from torchvision import transforms, datasets
from sklearn.metrics import pairwise_distances_argmin_min
from torch.utils.data import DataLoader, random_split


def get_codebook(path: str = "codebook.npy") -> np.ndarray:
    """Load pre-computed k-means codebook of patch embeddings."""
    return np.load(path)


def patches_to_ids(img: torch.Tensor, codebook: np.ndarray, patch_size: int = 16) -> np.ndarray:
    """
    Convert image patches into nearest codebook indices.
    img: torch.Tensor, shape [C, H, W], values in [0, 1].
    Returns: np.ndarray of shape [num_patches].
    """
    unfold = torch.nn.Unfold(kernel_size=patch_size, stride=patch_size)
    patches = unfold(img.unsqueeze(0))  # [1, C*ps*ps, num_patches]
    patches = patches.squeeze(0).transpose(0, 1).cpu().numpy()  # [num_patches, C*ps*ps]
    ids, _ = pairwise_distances_argmin_min(patches, codebook)
    return ids.astype(np.int64)


class GalaxyDatasetSSL(datasets.ImageFolder):
    """
    Dataset for SSL pretraining.
    Returns images + patch-level token labels (from codebook).
    """

    def __init__(self, root: str, codebook: np.ndarray, img_size: int = 224):
        self.codebook = codebook
        tfm = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
        ])
        super().__init__(root, transform=tfm)

    def __getitem__(self, idx: int):
        img, _ = super().__getitem__(idx)  # ignore class label for SSL
        patch_ids = patches_to_ids(img, self.codebook)
        return {
            "pixel_values": img,                            # [3, H, W]
            "labels": torch.tensor(patch_ids, dtype=torch.long),  # [num_patches]
        }


def get_galaxy_dataloaders(
    img_size=224,
    batch_size=128,
    num_workers=4,
    codebook_path="codebook.npy",
    val_split=0.2,
    seed=42,
):
    """
    Returns dataloaders for both SSL pretraining and supervised probing.
    """
    codebook = get_codebook(codebook_path)

    # SSL dataset for BEiT pretraining
    train_ssl = GalaxyDatasetSSL("data/galaxy10/train", codebook, img_size)

    # Supervised datasets for probing
    tfm_sup = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ])
    full_train = datasets.ImageFolder("data/galaxy10/train", transform=tfm_sup)
    test_sup   = datasets.ImageFolder("data/galaxy10/test", transform=tfm_sup)

    # Train/val split
    val_size = int(len(full_train) * val_split)
    train_size = len(full_train) - val_size
    torch.manual_seed(seed)
    train_sup, val_sup = random_split(full_train, [train_size, val_size])

    # Dataloaders
    dl_ssl   = DataLoader(train_ssl, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_train = DataLoader(train_sup, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_val   = DataLoader(val_sup, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    dl_test  = DataLoader(test_sup, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return dl_ssl, dl_train, dl_val, dl_test
