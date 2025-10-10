import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms, datasets
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader
import torchvision
from PIL import Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def imshow(tensor, title=None, ax=None, denormalize=True):
    if ax is None:
        fig, ax = plt.subplots()
    
    if denormalize:
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD).view(3, 1, 1)
        tensor = tensor * std + mean
        
    image = tensor.cpu().permute(1, 2, 0).numpy()
    image = np.clip(image, 0, 1)
    
    ax.imshow(image)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12)

def main(num_samples=4, mask_ratio=0.4):
    beit_augs = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.2, 1.0), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
        transforms.RandomSolarize(threshold=128, p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])
    
    plain_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])
    
    original_dataset = datasets.ImageFolder("data/galaxy10/train", transform=plain_transform)
    augmented_dataset = datasets.ImageFolder("data/galaxy10/train", transform=beit_augs)

    fig, axes = plt.subplots(nrows=num_samples, ncols=4, figsize=(10, 2.5 * num_samples))
    fig.suptitle("BEiT Pre-training Data Pipeline", fontsize=16, y=1.02)
    
    titles = ["Original Image", "BEiT Augmentation", "Image Patches", "Masked Patches (40%)"]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title)

    for i in range(num_samples):
        original_img_tensor, _ = original_dataset[i]
        augmented_img_tensor, _ = augmented_dataset[i]

        # --- Column 1: Original Image ---
        imshow(original_img_tensor, ax=axes[i, 0])

        # --- Column 2: Augmented Image ---
        imshow(augmented_img_tensor, ax=axes[i, 1])

        # --- Column 3 & 4: Patches and Masking ---
        patch_size = 16
        num_patches_per_dim = 224 // patch_size
        
        # Unfold into patches
        unfold = torch.nn.Unfold(kernel_size=patch_size, stride=patch_size)
        patches = unfold(augmented_img_tensor.unsqueeze(0))
        patches = patches.transpose(1, 2).reshape(-1, 3, patch_size, patch_size)
        
        # Create grid for Patched Image
        grid_img = transforms.ToPILImage()(torchvision.utils.make_grid(
            patches, nrow=num_patches_per_dim, padding=1, pad_value=0.5
        ))
        axes[i, 2].imshow(grid_img)
        axes[i, 2].axis('off')

        num_patches_total = patches.shape[0]
        num_masked = int(mask_ratio * num_patches_total)
        mask_indices = torch.randperm(num_patches_total)[:num_masked]
        masked_patches = patches.clone()
        masked_patches[mask_indices] = torch.zeros_like(patches[0])  # blacked-out masked patches

        masked_grid_img = transforms.ToPILImage()(torchvision.utils.make_grid(
            masked_patches, nrow=num_patches_per_dim, padding=1, pad_value=0.5
        ))
        axes[i, 3].imshow(masked_grid_img)
        axes[i, 3].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig("methodology_visualization.png", dpi=300, bbox_inches='tight')
    print("Saved to methodology_visualization.png")

if __name__ == '__main__':
    main()
