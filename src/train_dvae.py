import argparse
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
from pytorch_lightning.callbacks import TQDMProgressBar
from PIL import Image
import os
import numpy as np



# --- 1. dVAE Model Architecture ---
class VectorQuantizer(nn.Module):
    """
    The core quantization layer. It maps encoder outputs to the nearest
    vector in the codebook.
    """
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super(VectorQuantizer, self).__init__()
        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings
        
        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.uniform_(-1/self._num_embeddings, 1/self._num_embeddings)
        self._commitment_cost = commitment_cost

    def forward(self, inputs):
        # Flatten input
        flat_input = inputs.view(-1, self._embedding_dim)
        
        # Calculate distances
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self._embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self._embedding.weight.t()))
            
        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize and unflatten
        quantized = torch.matmul(encodings, self._embedding.weight).view(inputs.shape)
        
        # Loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self._commitment_cost * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach()
        
        return loss, quantized

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, bias=False)
        )
    
    def forward(self, x):
        return x + self._block(x)

class Encoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, embedding_dim):
        super(Encoder, self).__init__()
        self._conv_1 = nn.Conv2d(in_channels, num_hiddens // 2, kernel_size=4, stride=2, padding=1)
        self._conv_2 = nn.Conv2d(num_hiddens // 2, num_hiddens, kernel_size=4, stride=2, padding=1)
        self._conv_3 = nn.Conv2d(num_hiddens, num_hiddens, kernel_size=3, stride=1, padding=1)
        self._residual_stack = nn.Sequential(*[ResidualBlock(num_hiddens, num_hiddens) for _ in range(num_residual_layers)])
        self._final_conv = nn.Conv2d(num_hiddens, embedding_dim, kernel_size=1, stride=1)

    def forward(self, inputs):
        x = F.relu(self._conv_1(inputs))
        x = F.relu(self._conv_2(x))
        x = self._conv_3(x)
        x = self._residual_stack(x)
        return self._final_conv(x)

class Decoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers):
        super(Decoder, self).__init__()
        self._conv_1 = nn.Conv2d(in_channels, num_hiddens, kernel_size=3, stride=1, padding=1)
        self._residual_stack = nn.Sequential(*[ResidualBlock(num_hiddens, num_hiddens) for _ in range(num_residual_layers)])
        self._conv_trans_1 = nn.ConvTranspose2d(num_hiddens, num_hiddens // 2, kernel_size=4, stride=2, padding=1)
        self._conv_trans_2 = nn.ConvTranspose2d(num_hiddens // 2, 3, kernel_size=4, stride=2, padding=1)

    def forward(self, inputs):
        x = self._conv_1(inputs)
        x = self._residual_stack(x)
        x = F.relu(self._conv_trans_1(x))
        return self._conv_trans_2(x)

class dVAE(pl.LightningModule):
    def __init__(self, in_channels, embedding_dim, num_embeddings, lr, commitment_cost=0.25):
        super().__init__()
        self.save_hyperparameters()
        self._encoder = Encoder(in_channels, 128, 2, embedding_dim)
        self._pre_vq_conv = nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1, stride=1)
        self._vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self._decoder = Decoder(embedding_dim, 128, 2)

    def forward(self, x):
        z = self._encoder(x)
        z = self._pre_vq_conv(z)
        loss, quantized = self._vq(z)
        x_recon = self._decoder(quantized)
        return loss, x_recon

    def training_step(self, batch, batch_idx):
        patches = batch
        vq_loss, reconstructed_patches = self.forward(patches)
        recon_error = F.mse_loss(reconstructed_patches, patches)
        loss = recon_error + vq_loss
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        return optimizer
        
    def get_codebook(self):
        """Returns the learned codebook."""
        return self._vq._embedding.weight.data.cpu().numpy()

    def get_codes(self, x):
        """Encodes an image batch and returns the discrete token IDs."""
        self.eval()
        with torch.no_grad():
            z = self._encoder(x)
            z = self._pre_vq_conv(z)
            
            # Reshape to (B*H*W, C) for quantization
            z_flat = z.permute(0, 2, 3, 1).contiguous().view(-1, self.hparams.embedding_dim)
            
            # Get the codebook from the VQ layer
            codebook = self._vq._embedding.weight

            # Calculate distances and find the nearest token
            distances = (torch.sum(z_flat**2, dim=1, keepdim=True) 
                        + torch.sum(codebook**2, dim=1)
                        - 2 * torch.matmul(z_flat, codebook.t()))
            
            # Get the token IDs
            encoding_indices = torch.argmin(distances, dim=1)
            return encoding_indices

    def encode(self, x):
        """Encodes an image batch into quantized latent representations."""
        z = self._encoder(x)
        z = self._pre_vq_conv(z)
        _, quantized = self._vq(z)
        return quantized

    def decode(self, z):
        """Decodes quantized latents back into RGB images."""
        return self._decoder(z)

# --- 2. Dataset for Image Patches ---

class ImagePatchDataset(Dataset):
    def __init__(self, root_dir, patch_size=16, transform=None):
        self.root_dir = root_dir
        self.patch_size = patch_size
        self.transform = transform
        self.image_paths = []
        for class_folder in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_folder)
            if os.path.isdir(class_path):
                for img_name in os.listdir(class_path):
                    self.image_paths.append(os.path.join(class_path, img_name))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        # Unfold the image into patches
        unfold = nn.Unfold(kernel_size=self.patch_size, stride=self.patch_size)
        patches = unfold(image.unsqueeze(0))
        # Reshape to (Num_Patches, Channels, Patch_Size, Patch_Size)
        patches = patches.transpose(1, 2).reshape(-1, 3, self.patch_size, self.patch_size)
        
        # Return a random patch from the image
        rand_idx = torch.randint(0, patches.size(0), (1,)).item()
        return patches[rand_idx]

# --- 3. Main  ---

def main(args):
    pl.seed_everything(42)

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = ImagePatchDataset(args.data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    model = dVAE(
        in_channels=3,
        embedding_dim=256,
        num_embeddings=8192,
        lr=args.lr
    )

    trainer = pl.Trainer(
        devices=1,
        accelerator="gpu",
        precision="16-mixed" if args.fp16 else 32,
        max_epochs=args.epochs,
        callbacks=[TQDMProgressBar(refresh_rate=10)]
    )
    
    trainer.fit(model, dataloader)
    
    # Save the final trained model checkpoint
    trainer.save_checkpoint(args.ckpt_out)
    print(f"Saved dVAE model checkpoint to {args.ckpt_out}")
    
    # Save the learned codebook from the trained model
    codebook = model.get_codebook()
    np.save(args.codebook_out, codebook)
    print(f"Saved dVAE codebook to {args.codebook_out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a dVAE to create a visual tokenizer.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the training data directory.")
    parser.add_argument("--codebook_out", type=str, default="codebook_dvae.npy")
    parser.add_argument("--ckpt_out", type=str, default="dvae_galaxy_tokenizer.ckpt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    main(args)