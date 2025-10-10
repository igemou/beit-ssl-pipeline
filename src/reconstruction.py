import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from train_dvae import dVAE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dvae = dVAE.load_from_checkpoint("dvae_galaxy_tokenizer.ckpt").to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
test_data = datasets.ImageFolder("data/galaxy10/test", transform=transform)
test_loader = DataLoader(test_data, batch_size=8, shuffle=True)

imgs, _ = next(iter(test_loader))
imgs = imgs.to(device)

with torch.no_grad():
    z = dvae.encode(imgs)
    recon = dvae.decode(z)

def show_recon_side_by_side(orig, recon, n=3, save_path="recon.png"):
    orig = orig[:n].cpu()
    recon = recon[:n].cpu().clamp(0, 1)

    # Stack as [orig1, recon1, orig2, recon2, ...]
    pairs = torch.stack([orig, recon], dim=1).view(-1, *orig.shape[1:])
    grid = make_grid(pairs, nrow=2, pad_value=1)

    plt.figure(figsize=(8, 2 * n))
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.title("Original (left) vs Reconstruction (right)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"[INFO] Saved reconstruction grid to {save_path}")

show_recon_side_by_side(imgs, recon)
