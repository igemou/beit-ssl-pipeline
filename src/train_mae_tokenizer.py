import argparse
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
from get_data import get_galaxy_dataloaders
from pytorch_lightning.callbacks import TQDMProgressBar

def set_matmul_precision():
    """Sets matmul precision for better performance on modern GPUs."""
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

class MAE(nn.Module):
    def __init__(self, encoder, decoder_dim=512, decoder_depth=6, decoder_heads=8):
        super().__init__()
        self.encoder = encoder
        self.encoder_dim = encoder.embed_dim
        self.patch_size = encoder.patch_embed.patch_size[0]

        # Decoder components
        self.decoder_embed = nn.Linear(self.encoder_dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        
        # This position embedding is for the full sequence (visible + masked)
        # We add 1 for the [CLS] token, following ViT practice
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.encoder.patch_embed.num_patches + 1, decoder_dim))

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim, nhead=decoder_heads, dim_feedforward=decoder_dim * 4, batch_first=True
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        
        self.decoder_pred = nn.Linear(decoder_dim, self.patch_size ** 2 * 3)

    def random_masking(self, x, mask_ratio):
        """Generates indices for random masking."""
        N, L, D = x.shape  # (Batch, Sequence Length, Dimension)
        len_keep = int(L * (1 - mask_ratio))
        
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        ids_keep = ids_shuffle[:, :len_keep]
        
        # Generate the boolean mask for the original, un-shuffled sequence
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore).bool()
        
        return ids_keep, mask, ids_restore

    def forward(self, x, mask_ratio=0.75):
        # --- ENCODER ---
        x_patches = self.encoder.patch_embed(x)
        x_patches = x_patches + self.encoder.pos_embed[:, 1:, :] # Add positional encoding

        ids_keep, mask, ids_restore = self.random_masking(x_patches, mask_ratio)
        x_visible = torch.gather(x_patches, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, self.encoder_dim))

        for blk in self.encoder.blocks:
            x_visible = blk(x_visible)
        x_visible = self.encoder.norm(x_visible)

        # --- DECODER ---
        x_visible_decoded = self.decoder_embed(x_visible)

        B, L_vis, D_dec = x_visible_decoded.shape
        num_masked = ids_restore.shape[1] - L_vis
        mask_tokens = self.mask_token.repeat(B, num_masked, 1)
        
        x_full_placeholder = torch.cat([x_visible_decoded, mask_tokens], dim=1)
        
        x_full = torch.gather(x_full_placeholder, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D_dec))
        x_full = x_full + self.decoder_pos_embed[:, 1:, :] # Add decoder positional encoding

        x_decoded = self.decoder(x_full)
        
        x_masked_pred = x_decoded[mask]

        x_pixel_pred = self.decoder_pred(x_masked_pred)
        
        return x_pixel_pred, mask


class MAETrainingModule(pl.LightningModule):
    def __init__(self, lr=1e-4, weight_decay=0.05):
        super().__init__()
        self.save_hyperparameters()
        encoder = timm.create_model('vit_small_patch16_224', pretrained=False)
        self.model = MAE(encoder)

    def training_step(self, batch, batch_idx):
        images = batch["pixel_values"]
        pred_pixels, mask = self.model(images) # pred_pixels is now shape (Num_Masked_Tokens, Patch_Dim)
        
        unfold = nn.Unfold(kernel_size=self.model.patch_size, stride=self.model.patch_size)
        target_patches = unfold(images).transpose(1, 2)
        
        target_masked = target_patches[mask]
        
        loss = nn.functional.mse_loss(pred_pixels, target_masked)
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.trainer.estimated_stepping_batches)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

def main(args):
    pl.seed_everything(42)
    set_matmul_precision()
    
    dl_ssl, _, _, _ = get_galaxy_dataloaders(
        img_size=224,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mae_augs=True,
        label_dir=None
    )

    model = MAETrainingModule(lr=args.lr, weight_decay=args.weight_decay)
    
    trainer = pl.Trainer(
        devices=args.devices,
        accelerator="gpu",
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed",
        max_epochs=args.epochs,
        callbacks=[TQDMProgressBar(refresh_rate=10)]
    )
    
    trainer.fit(model, dl_ssl)
    
    encoder_state_dict = model.model.encoder.state_dict()
    torch.save(encoder_state_dict, args.out_file)
    print(f"Saved trained MAE encoder to {args.out_file}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an MAE from scratch on Galaxy10.")
    parser.add_argument("--out_file", type=str, default="mae_galaxy_encoder.ckpt")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--devices", type=int, default=4)
    args = parser.parse_args()
    main(args)