#!/usr/bin/env python
"""
BEiT Pretraining on Galaxy10 with k-means tokenizer targets.
"""

import argparse
import torch
import pytorch_lightning as pl
import torch.optim as optim
from transformers import BeitConfig, BeitForMaskedImageModeling
from get_data import get_galaxy_dataloaders


class BEiTPretrain(pl.LightningModule):
    def __init__(self, lr: float, weight_decay: float, mask_ratio: float = 0.4):
        super().__init__()
        config = BeitConfig()
        self.model = BeitForMaskedImageModeling(config)

        # Ensure mask token exists
        if self.model.beit.embeddings.mask_token is None:
            self.model.beit.embeddings.mask_token = torch.nn.Parameter(
                torch.zeros(1, 1, config.hidden_size)
            )
            torch.nn.init.normal_(self.model.beit.embeddings.mask_token, std=0.02)

        self.lr = lr
        self.weight_decay = weight_decay
        self.mask_ratio = mask_ratio

    def random_masking(self, batch_size: int, num_patches: int, device) -> torch.Tensor:
        num_masked = int(self.mask_ratio * num_patches)
        mask = torch.zeros(batch_size, num_patches, dtype=torch.bool, device=device)
        for i in range(batch_size):
            idx = torch.randperm(num_patches, device=device)[:num_masked]
            mask[i, idx] = True
        return mask

    def training_step(self, batch, _):
        pixel_values = batch["pixel_values"].to(self.device)
        labels = batch["labels"].to(self.device)
        B = pixel_values.size(0)

        num_patches = (self.model.config.image_size // self.model.config.patch_size) ** 2
        bool_masked_pos = self.random_masking(B, num_patches, self.device)

        outputs = self.model(
            pixel_values=pixel_values,
            bool_masked_pos=bool_masked_pos,
            labels=labels,
            return_dict=True,
        )
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)


def main(args):
    pl.seed_everything(42)
    dl_ssl, _, _, _ = get_galaxy_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        codebook_path=args.codebook,
    )

    model = BEiTPretrain(lr=args.lr_pretrain, weight_decay=args.weight_decay)

    trainer = pl.Trainer(
        max_epochs=args.epochs_pretrain,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if args.fp16 else 32,
    )
    trainer.fit(model, dl_ssl)
    trainer.save_checkpoint(args.ckpt_out)
    print(f"[INFO] Pretrained checkpoint saved to {args.ckpt_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr_pretrain", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--epochs_pretrain", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--ckpt_out", type=str, default="beit_pretrained.ckpt")
    parser.add_argument("--codebook", type=str, default="codebook.npy")
    args = parser.parse_args()
    main(args)
