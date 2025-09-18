import os, glob, random
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

class GalaxyUnlabeled(Dataset):
    def __init__(self, root, image_size=224, split='train', val_ratio=0.1, seed=42, augment=None):
        self.paths = sorted([p for p in glob.glob(os.path.join(root, '**', '*'), recursive=True)
                             if p.lower().endswith(('.jpg','.jpeg','.png'))])
        random.Random(seed).shuffle(self.paths)
        n = len(self.paths); cut = int((1 - val_ratio) * n)
        self.paths = self.paths[:cut] if split == 'train' else self.paths[cut:]
        aug = augment or {}
        augs = [T.RandomResizedCrop(image_size) if aug.get('random_resized_crop', True)
                else T.Resize((image_size, image_size))]
        if aug.get('horizontal_flip', True): augs.append(T.RandomHorizontalFlip())
        if aug.get('rotation_degrees', 0): augs.append(T.RandomRotation(aug['rotation_degrees']))
        if aug.get('color_jitter', 0): augs.append(T.ColorJitter(aug['color_jitter'], aug['color_jitter']))
        augs += [T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)]
        self.tf = T.Compose(augs)

    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return self.tf(img)

class GalaxyLabeled(Dataset):
    """CSV columns: path,label (path may be relative to root)."""
    def __init__(self, root, labels_csv, image_size=224, split='train', val_ratio=0.2, seed=42):
        df = pd.read_csv(labels_csv)
        paths = [p if os.path.isabs(p) else os.path.join(root, p) for p in df['path']]
        labels = df['label'].astype(int).tolist()
        idx = list(range(len(paths))); random.Random(seed).shuffle(idx)
        cut = int((1 - val_ratio) * len(idx)); sel = idx[:cut] if split=='train' else idx[cut:]
        self.paths = [paths[i] for i in sel]; self.labels = [labels[i] for i in sel]
        self.tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return self.tf(img), self.labels[i]

def make_ssl_loaders(root, image_size, batch_size, num_workers, augment):
    train = GalaxyUnlabeled(root, image_size=image_size, split='train', augment=augment)
    val   = GalaxyUnlabeled(root, image_size=image_size, split='val',   augment={**augment, 'color_jitter':0})
    return (DataLoader(train, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True),
            DataLoader(val,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True))
