import torch
import os
import numpy as np
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from PIL import Image

def get_codebook(path: str) -> np.ndarray:
    """Load a pre-computed codebook from a .npy file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Codebook file not found at: {path}")
    return np.load(path)
    
class GalaxyDataset(datasets.ImageFolder):
    """
    A unified dataset class that handles data for both pre-training and linear probing.
    """
    def __init__(self, root: str, img_size: int, label_dir: str = None, task: str = 'probing_train'):
        super().__init__(root, transform=None)
        self.label_dir = label_dir
        self.task = task

        if self.task == 'pretraining':
            print("[INFO] Using BEiT augmentations for masked token prediction pre-training.")
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0), interpolation=Image.BICUBIC),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
                transforms.RandomGrayscale(p=0.2),
                transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
                transforms.RandomSolarize(threshold=128, p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
            ])
        elif self.task == 'probing_train':
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        elif self.task in ['probing_val', 'probing_test']:
            self.transform = transforms.Compose([
                transforms.Resize(img_size),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __getitem__(self, idx: int):
        path, class_label = self.samples[idx]
        pil_image = self.loader(path)
        img_tensor = self.transform(pil_image)

        if self.task == 'pretraining':
            item = {"pixel_values": img_tensor}
            if self.label_dir:
                base_filename = os.path.basename(path)
                label_name = os.path.splitext(base_filename)[0] + ".npy"
                label_path = os.path.join(self.label_dir, label_name)
                try:
                    item["labels"] = torch.from_numpy(np.load(label_path))
                except FileNotFoundError:
                    raise FileNotFoundError(f"Pre-computed label file not found at: {label_path}")
            return item
        else:
            return img_tensor, class_label

def get_galaxy_dataloaders(
    img_size: int,
    batch_size: int,
    num_workers: int,
    label_dir: str = None,
    task: str = 'probing', 
    data_dir: str = "data/galaxy10",
):
    """
    Creates and returns the appropriate dataloaders based on the task.
    """
    if task == 'pretraining':
        print("--- Setting up dataloaders for PRE-TRAINING ---")
        full_dataset = GalaxyDataset(
            root=f"{data_dir}/train",
            img_size=img_size,
            label_dir=label_dir,
            task='pretraining'
        )

        val_split = 0.05
        val_size = int(len(full_dataset) * val_split)
        train_size = len(full_dataset) - val_size
        torch.manual_seed(42)
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

        print(f"[INFO] SSL Data: {train_size} train / {val_size} val samples.")

        dl_train = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=True if num_workers > 0 else False
        )

        dl_val = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=True if num_workers > 0 else False
        )

        return dl_train, dl_val, None, None  

    elif task == 'probing':
        train_dataset_full = GalaxyDataset(f"{data_dir}/train", img_size=img_size, task='probing_train')
        train_size = int(0.8 * len(train_dataset_full))
        val_size = len(train_dataset_full) - train_size
        train_sup, val_sup = random_split(train_dataset_full, [train_size, val_size], generator=torch.Generator().manual_seed(42))
        val_sup.dataset = GalaxyDataset(f"{data_dir}/train", img_size=img_size, task='probing_val')
        test_sup = GalaxyDataset(f"{data_dir}/test", img_size=img_size, task='probing_test')

        dl_train = DataLoader(train_sup, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        dl_val = DataLoader(val_sup, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        dl_test = DataLoader(test_sup, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        print(f"[INFO] Supervised Data: {len(train_sup)} train, {len(val_sup)} val, {len(test_sup)} test samples.")
        return None, dl_train, dl_val, dl_test

    else:
        raise ValueError(f"Unknown task: {task}. Choose 'pretraining' or 'probing'.")

