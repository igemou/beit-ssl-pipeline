# get_data.py
from datasets import load_dataset
from torchvision import transforms
from torch.utils.data import DataLoader

def get_galaxy_dataloaders(img_size=224, batch_size=64, num_workers=4):
    print("Downloading Galaxy10-Decals split from HF…")
    ds = load_dataset("matthieulel/galaxy10_decals")

    # Basic transforms
    transform_ssl = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # adjust if needed
    ])

    transform_lp = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    def tf_ssl(batch):
        batch["pixel_values"] = [transform_ssl(x) for x in batch["image"]]
        return batch

    def tf_lp(batch):
        batch["pixel_values"] = [transform_lp(x) for x in batch["image"]]
        return batch

    ds_ssl = ds["train"].with_transform(tf_ssl)
    ds_train = ds["train"].train_test_split(test_size=0.2, seed=42)
    train_lp = ds_train["train"].with_transform(tf_lp)
    test_lp = ds_train["test"].with_transform(tf_lp)

    dl_ssl = DataLoader(ds_ssl, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_train = DataLoader(train_lp, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_test = DataLoader(test_lp, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return dl_ssl, dl_train, dl_test
