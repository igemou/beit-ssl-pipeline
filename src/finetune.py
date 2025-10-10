"""
Full fine-tuning on top of a pretrained BEiT backbone.
"""

import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim
import argparse
import yaml
from model import get_unfrozen_backbone, LinearProbe
from get_data import get_galaxy_dataloaders
from pytorch_lightning.callbacks import TQDMProgressBar

class FineTuneModule(pl.LightningModule):
    def __init__(self, hidden_size: int, num_classes: int, lr: float, ckpt_path: str):
        super().__init__()
        backbone = get_unfrozen_backbone(ckpt_path)
        self.model = LinearProbe(backbone, hidden_size, num_classes)
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr

    def training_step(self, batch, _):
        imgs, labels = batch
        out = self.model(imgs)
        loss = self.criterion(out, labels)
        acc = (out.argmax(1) == labels).float().mean()
        self.log_dict({"train_loss": loss, "train_acc": acc}, prog_bar=True)
        return loss

    def validation_step(self, batch, _):
        imgs, labels = batch
        out = self.model(imgs)
        acc = (out.argmax(1) == labels).float().mean()
        self.log("val_acc", acc, prog_bar=True)

    def test_step(self, batch, _):
        imgs, labels = batch
        out = self.model(imgs)
        acc = (out.argmax(1) == labels).float().mean()
        self.log("test_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.05)

def main(args):
    pl.seed_everything(args.seed, workers=True)

    # Labeled data for fine-tuning
    _, dl_train, dl_val, dl_test = get_galaxy_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        task='probing'
    )

    module = FineTuneModule(
        hidden_size=768,
        num_classes=10,
        lr=args.lr_finetune,
        ckpt_path=args.ckpt_path
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs_finetune,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if args.fp16 else 32,
        callbacks=[TQDMProgressBar(refresh_rate=10)]
    )

    trainer.fit(module, dl_train, dl_val)
    trainer.test(module, dl_test)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--lr_finetune", type=float, default=1e-5)
    parser.add_argument("--epochs_finetune", type=int, default=25)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args_cfg, _ = parser.parse_known_args()
    cfg = yaml.safe_load(open(args_cfg.config))
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--image_size", type=int, default=cfg["image_size"])
    parser.add_argument("--batch_size", type=int, default=cfg["batch_size"])
    parser.add_argument("--num_workers", type=int, default=cfg["num_workers"])
    parser.add_argument("--fp16", action="store_true", default=cfg.get("fp16", False))
    args = parser.parse_args()
    main(args)
