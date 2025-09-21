import argparse
import numpy as np
import torch
import pytorch_lightning as pl
import torch.optim as optim
from transformers import BeitConfig, BeitForMaskedImageModeling
from get_data import get_galaxy_dataloaders


def set_matmul_precision():
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


class BEiTPretrain(pl.LightningModule):
    """
    BEiT Masked Image Modeling from random init.
    Expects batches as dicts with:
      - batch["pixel_values"]: [B, 3, H, W]
      - batch["labels"]:       [B, P] (patch token IDs from your k-means codebook)
    """
    def __init__(self, lr, weight_decay, mask_ratio=0.4, image_size=224, patch_size=16, vocab_size=8192):
        super().__init__()
        self.save_hyperparameters()

        config = BeitConfig(
            image_size=image_size,
            patch_size=patch_size,
            vocab_size=vocab_size,   # must equal the k-means codebook size
        )
        self.model = BeitForMaskedImageModeling(config)

        if self.model.beit.embeddings.mask_token is None:
            self.model.beit.embeddings.mask_token = torch.nn.Parameter(
                torch.zeros(1, 1, config.hidden_size)
            )
            torch.nn.init.normal_(self.model.beit.embeddings.mask_token, std=0.02)

        self.lr = lr
        self.weight_decay = weight_decay
        self.mask_ratio = mask_ratio

    @staticmethod
    def _num_patches(image_size, patch_size):
        return (image_size // patch_size) ** 2

    def random_masking(self, B, P, device):
        """
        Vectorized random mask: returns a boolean tensor of shape [B, P].
        Exactly round(mask_ratio * P) tokens per image are masked.
        """
        k = int(round(self.mask_ratio * P))
        # Random scores -> top-k True, rest False
        scores = torch.rand(B, P, device=device)
        idx = torch.topk(scores, k=k, dim=1, largest=True).indices
        mask = torch.zeros(B, P, dtype=torch.bool, device=device)
        mask.scatter_(1, idx, True)
        return mask

    def training_step(self, batch, _):
        pixel_values = batch["pixel_values"].to(self.device)  # [B, 3, H, W]
        labels = batch["labels"].to(self.device)              # [B, P] (k-means token ids)

        B = pixel_values.size(0)
        P = self._num_patches(self.model.config.image_size, self.model.config.patch_size)

        assert labels.dim() == 2 and labels.size(0) == B and labels.size(1) == P, \
            f"labels must be [B,P]. Got {tuple(labels.shape)} but expected ({B},{P})."

        # 2-D boolean mask [B, P]
        bool_masked_pos = self.random_masking(B, P, pixel_values.device)

        # BEiT loss is computed on masked positions only.
        labels_masked = labels[bool_masked_pos]  # shape [M], where M = B * k

        if self.global_step == 0 and self.current_epoch == 0:
            # One-time debug
            print(f"[DEBUG] pixel_values: {tuple(pixel_values.shape)}")
            print(f"[DEBUG] labels:       {tuple(labels.shape)}")
            print(f"[DEBUG] mask:         {tuple(bool_masked_pos.shape)}")
            print(f"[DEBUG] labels(mask): {tuple(labels_masked.shape)}")

        outputs = self.model(
            pixel_values=pixel_values,
            bool_masked_pos=bool_masked_pos,  # [B,P] boolean
            labels=labels_masked,             # [M]
            return_dict=True,
        )
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)


def main(args):
    pl.seed_everything(42)
    set_matmul_precision()

    # If codebook has a different size, set --vocab_size accordingly
    dl_ssl, _, _, _ = get_galaxy_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        codebook_path=args.codebook_path,
        val_split=0.2,  # for probing later
    )

    model = BEiTPretrain(
        lr=args.lr_pretrain,
        weight_decay=args.weight_decay,
        mask_ratio=args.mask_ratio,
        image_size=args.image_size,
        patch_size=args.patch_size,
        vocab_size=args.vocab_size,
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs_pretrain,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices,
        precision="16-mixed" if args.fp16 else 32,
        log_every_n_steps=10,
    )
    trainer.fit(model, dl_ssl)
    trainer.save_checkpoint(args.ckpt_out)
    print(f"[INFO] Pretrained checkpoint saved to {args.ckpt_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--codebook_path", type=str, default="codebook.npy")
    parser.add_argument("--lr_pretrain", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--epochs_pretrain", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--patch_size", type=int, default=16)     
    parser.add_argument("--vocab_size", type=int, default=8192)  
    parser.add_argument("--mask_ratio", type=float, default=0.4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--ckpt_out", type=str, default="beit_pretrained.ckpt")
    args = parser.parse_args()

    main(args)
