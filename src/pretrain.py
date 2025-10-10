import argparse
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from transformers import BeitConfig, BeitForMaskedImageModeling
from get_data import get_galaxy_dataloaders, get_codebook
from pytorch_lightning.callbacks import TQDMProgressBar
import timm
from pytorch_lightning.callbacks import EarlyStopping
from train_dvae import dVAE 
from pytorch_lightning.callbacks import ModelCheckpoint

def set_matmul_precision():
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

class BEiTPretrain(pl.LightningModule):
    def __init__(self, lr, weight_decay, mask_ratio=0.4, image_size=224, patch_size=16, vocab_size=8192, use_scheduler: bool = False,
                 on_the_fly_tokenization: bool = False,
                 tokenizer_type: str = None,
                 tokenizer_ckpt: str = None, 
                 codebook_path: str = None):
        super().__init__()
        self.save_hyperparameters()

        config = BeitConfig(
            image_size=image_size, patch_size=patch_size, vocab_size=vocab_size, use_mask_token=True
        )
        self.model = BeitForMaskedImageModeling(config)

        self.tokenizer = None
        if self.hparams.on_the_fly_tokenization:
            print(f"[INFO] Initializing ON-THE-FLY tokenizer ({tokenizer_type}).")
            self.codebook = get_codebook(codebook_path)
            
            if tokenizer_type == 'dino':
                self.tokenizer = timm.create_model('vit_small_patch16_224.dino', pretrained=True)
            elif tokenizer_type == 'mae_custom':
                encoder = timm.create_model('vit_small_patch16_224', pretrained=False)
                checkpoint = torch.load(self.hparams.tokenizer_ckpt, map_location='cpu')
                state_dict = checkpoint.get("state_dict", checkpoint)
                encoder.load_state_dict(state_dict, strict=False)
                self.tokenizer = encoder
            # --- ADDED DVAE LOGIC ---
            elif tokenizer_type == 'dvae':
                dvae_model = dVAE.load_from_checkpoint(self.hparams.tokenizer_ckpt)
                self.tokenizer = dvae_model._encoder
            # --- END OF DVAE LOGIC ---

            for param in self.tokenizer.parameters():
                param.requires_grad = False

    def on_train_start(self):
        if self.tokenizer:
            self.tokenizer.to(self.device)
            self.codebook = torch.from_numpy(self.codebook).float().to(self.device)

    def _on_the_fly_tokenize(self, pixel_values):
        with torch.no_grad():
            self.tokenizer.eval()
            
            if self.hparams.tokenizer_type in ['dino', 'mae_custom']:
                patch_features = self.tokenizer.forward_features(pixel_values)
                if isinstance(patch_features, dict):
                    patch_features = patch_features.get("x", next(iter(patch_features.values())))
                patch_features = patch_features[:, 1:, :]
                patch_features_flat = patch_features.reshape(-1, patch_features.shape[-1])
            elif self.hparams.tokenizer_type == 'dvae':
                feature_map = self.tokenizer(pixel_values)
                B, D, H, W = feature_map.shape
                patch_features_flat = feature_map.permute(0, 2, 3, 1).reshape(B * H * W, D)
            
            # Normalize embeddings for cosine-based assignment
            patch_features_flat = F.normalize(patch_features_flat, dim=-1)
            codebook_norm = F.normalize(self.codebook, dim=-1)

            # Compute distance (Euclidean on normalized = cosine distance)
            with torch.cuda.amp.autocast(enabled=False):
                dist = torch.cdist(patch_features_flat.float(), codebook_norm.float())

            labels_flat = torch.argmin(dist, dim=1)

            return labels_flat.reshape(pixel_values.size(0), -1)

    def random_masking(self, B, P, device):
        len_keep = int(P * (1 - self.hparams.mask_ratio))
        noise = torch.rand(B, P, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        mask = torch.ones(B, P, device=device, dtype=torch.bool)
        mask.scatter_(1, ids_shuffle[:, :len_keep], False)
        return mask

    @staticmethod
    def _num_patches(image_size, patch_size):
        return (image_size // patch_size) ** 2

    def training_step(self, batch, _):
        pixel_values = batch["pixel_values"]
        labels = batch["labels"]

        #align dVAE tokens to ViT patch grid
        expected_patches = self._num_patches(self.hparams.image_size, self.hparams.patch_size)
        if labels.shape[1] > expected_patches:
            B, P_large = labels.shape
            grid_size_large = int(P_large ** 0.5)
            grid_size_small = self.hparams.image_size // self.hparams.patch_size

            assert grid_size_large % grid_size_small == 0, \
                f"Non-divisible grid sizes: {grid_size_large} vs {grid_size_small}"

            labels_grid = labels.view(B, 1, grid_size_large, grid_size_large)
            downsampled_labels_grid = F.interpolate(
                labels_grid.float(),
                size=(grid_size_small, grid_size_small),
                mode="nearest"
            )
            labels = downsampled_labels_grid.squeeze(1).long()
        if labels.dim() == 3:                  # (B, H, W) -> (B, H*W)
            labels = labels.flatten(1)
        B, P = labels.shape

        bool_masked_pos = self.random_masking(B, P, pixel_values.device)
        assert bool_masked_pos.shape == (B, P)

        # Flatten labels to match BEiT expectations
        masked_labels = labels[bool_masked_pos]

        outputs = self.model(
            pixel_values=pixel_values,
            bool_masked_pos=bool_masked_pos,
            labels=masked_labels,
            return_dict=True,
        )

        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, _):
        pixel_values = batch["pixel_values"]
        labels = batch["labels"]

        expected_patches = self._num_patches(self.hparams.image_size, self.hparams.patch_size)
        if labels.shape[1] > expected_patches:
            B, P_large = labels.shape
            grid_size_large = int(P_large ** 0.5)
            grid_size_small = self.hparams.image_size // self.hparams.patch_size
            labels = F.interpolate(
                labels.view(B, 1, grid_size_large, grid_size_large).float(),
                size=(grid_size_small, grid_size_small),
                mode="nearest",
            ).squeeze(1).long()
        
        if labels.dim() == 3:                  # (B, H, W) -> (B, H*W)
            labels = labels.flatten(1)

        B, P = labels.shape
        bool_masked_pos = self.random_masking(B, P, pixel_values.device)

        masked_labels = labels[bool_masked_pos]

        with torch.no_grad():
            outputs = self.model(
                pixel_values=pixel_values,
                bool_masked_pos=bool_masked_pos,
                labels=masked_labels,
                return_dict=True,
            )
        val_loss = outputs.loss
        self.log("val_loss", val_loss, prog_bar=True, on_epoch=True, sync_dist=True)
        return val_loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.model.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        if self.hparams.use_scheduler and self.trainer is not None:
            steps = self.trainer.estimated_stepping_batches
            scheduler = OneCycleLR(optimizer, max_lr=self.hparams.lr, total_steps=steps)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        return optimizer

def main(args):
    pl.seed_everything(42)
    set_matmul_precision()

    dl_train, dl_val, _, _ = get_galaxy_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        label_dir=args.label_dir,
        task='pretraining'
    )
    on_the_fly = args.label_dir is None
    base_lr = args.lr_pretrain
    global_batch = args.batch_size * args.devices
    scaled_lr = base_lr * (global_batch / 256)
    print(f"[INFO] Using scaled LR: {scaled_lr:.2e} (global batch = {global_batch})")

    model = BEiTPretrain(
        lr=scaled_lr, 
        weight_decay=args.weight_decay,
        mask_ratio=args.mask_ratio,
        image_size=args.image_size,
        patch_size=args.patch_size,
        vocab_size=args.vocab_size,
        use_scheduler=args.use_scheduler,
        on_the_fly_tokenization=on_the_fly,
        tokenizer_type=args.tokenizer_type,
        tokenizer_ckpt=args.tokenizer_ckpt, 
        codebook_path=args.codebook_path
    )

    # Save the best model based on validation loss
    checkpoint_cb = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best-{epoch:02d}-{val_loss:.4f}",
        save_weights_only=True,  
    )

    early_stop_cb = EarlyStopping(
        monitor="val_loss",
        patience=20,
        mode="min",
        min_delta=0.0,
        verbose=True,
    )

    trainer = pl.Trainer(
        devices=args.devices,
        strategy="ddp_find_unused_parameters_true",
        accelerator="gpu",
        precision="16-mixed" if args.fp16 else 32,
        max_epochs=args.epochs_pretrain,
        callbacks=[TQDMProgressBar(refresh_rate=10), early_stop_cb, checkpoint_cb],
        overfit_batches=args.overfit_batches,
    )

    trainer.fit(model, dl_train, dl_val)
    trainer.save_checkpoint(args.ckpt_out)
    print(f"Pretrained checkpoint saved to {args.ckpt_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run BEiT pre-training on Galaxy10.")
    parser.add_argument("--tokenizer_type", type=str, default='dino',
                    choices=['dino', 'mae_pretrained', 'mae_custom', 'dvae'],
                    help="Choose tokenizer strategy.")
    parser.add_argument("--lr_pretrain", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--epochs_pretrain", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--use_scheduler", action="store_true", default=True)
    parser.add_argument("--strong_augs", action="store_true")
    parser.add_argument("--label_dir", type=str, default=None)
    parser.add_argument("--ckpt_out", type=str, default="beit_pretrained.ckpt")
    parser.add_argument("--overfit_batches", type=int, default=0)
    parser.add_argument("--codebook_path", type=str, default="codebook_dino.npy")
    parser.add_argument("--tokenizer_ckpt", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--mask_ratio", type=float, default=0.4)
    args = parser.parse_args()
    main(args)

