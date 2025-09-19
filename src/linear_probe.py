#!/usr/bin/env python
"""
Linear probe training on top of frozen BEiT backbone.
"""

import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim
import argparse
import yaml
from model import get_backbone, LinearProbe
from get_data import get_galaxy_dataloaders


class LinearProbeModule(pl.LightningModule):
    def __init__(self, hidden_size: int, num_classes: int, lr: float):
        super().__init__()
        backbone = get_backbone()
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
        return optim.SGD(self.model.classifier.parameters(), lr=self.lr, momentum=0.9, weight_decay=0.0)


def main(args):
    pl.seed_everything(args.seed)

    _, dl_train, dl_val, dl_test = get_galaxy_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    module = LinearProbeModule(hidden_size=768, num_classes=10, lr=args.lr_probe)

    trainer = pl.Trainer(
        max_epochs=args.epochs_probe,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if args.fp16 else 32,
    )

    trainer.fit(module, dl_train, dl_val)
    trainer.test(module, dl_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args_cfg, _ = parser.parse_known_args()
    cfg = yaml.safe_load(open(args_cfg.config))

    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--image_size", type=int, default=cfg["image_size"])
    parser.add_argument("--batch_size", type=int, default=cfg["batch_size"])
    parser.add_argument("--num_workers", type=int, default=cfg["num_workers"])
    parser.add_argument("--lr_probe", type=float, default=cfg["lr_probe"])
    parser.add_argument("--epochs_probe", type=int, default=cfg["epochs_probe"])
    parser.add_argument("--fp16", action="store_true", default=cfg.get("fp16", False))

    args = parser.parse_args()
    main(args)
