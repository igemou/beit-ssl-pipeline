import os
import torch
from datasets import load_dataset
from torchvision import transforms
from torch.utils.data import DataLoader

def download_and_save(dataset_name="matthieulel/galaxy10_decals", out_dir="data/galaxy10"):
    if os.path.exists(out_dir):
        print(f"Found existing dataset at {out_dir}, skipping download.")
        return out_dir

    print(f"Downloading {dataset_name} to {out_dir} ...")
    ds = load_dataset(dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    for split in ds.keys():
        for i, row in enumerate(ds[split]):
            img, label = row["image"], row["label"]
            split_dir = os.path.join(out_dir, split, str(label))
            os.makedirs(split_dir, exist_ok=True)
            img.save(os.path.join(split_dir, f"{i}.png"))

    print(f"Dataset saved under {out_dir}/")
    return out_dir


def get_galaxy_dataloaders(img_size=224, batch_size=64, num_workers=4, local_dir="data/galaxy10", seed=42):
    local_dir = download_and_save(out_dir=local_dir)

    ds = load_dataset("imagefolder", data_dir=local_dir)

    transform_ssl = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    transform_lp = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    # SSL pretraining: whole train split, unlabeled
    ds_ssl = ds["train"].with_transform(lambda x: {
        "pixel_values": torch.stack([transform_ssl(img) for img in x["image"]]),
        "label": torch.tensor(x["label"]),
    })

    # For linear probing: split train into train/val
    ds_split = ds["train"].train_test_split(test_size=0.2, seed=seed, shuffle=True)

    ds_probe_train = ds_split["train"].with_transform(lambda x: {
        "pixel_values": torch.stack([transform_lp(img) for img in x["image"]]),
        "label": torch.tensor(x["label"]),
    })
    ds_probe_val = ds_split["test"].with_transform(lambda x: {
        "pixel_values": torch.stack([transform_lp(img) for img in x["image"]]),
        "label": torch.tensor(x["label"]),
    })

    # Official test split (never used in training)
    ds_probe_test = ds["test"].with_transform(lambda x: {
        "pixel_values": torch.stack([transform_lp(img) for img in x["image"]]),
        "label": torch.tensor(x["label"]),
    })

    # Dataloaders
    dl_ssl = DataLoader(ds_ssl, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_probe_train = DataLoader(ds_probe_train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_probe_val = DataLoader(ds_probe_val, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    dl_probe_test = DataLoader(ds_probe_test, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return dl_ssl, dl_probe_train, dl_probe_val, dl_probe_test
    

if __name__ == "__main__":
    dl_ssl, dl_train, dl_test = get_galaxy_dataloaders()
    batch = next(iter(dl_ssl))
    print("SSL batch pixel_values:", batch["pixel_values"].shape)  # (B, C, H, W)
    print("SSL batch labels:", batch["label"][:5])
