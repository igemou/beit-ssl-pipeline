import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim
import yaml

from model import get_backbone, LinearProbe
from get_data import get_galaxy_dataloaders

class LinearProbeModule(pl.LightningModule):
    def __init__(self, hidden_size, num_classes, lr):
        super().__init__()
        backbone = get_backbone()
        self.model = LinearProbe(backbone, hidden_size, num_classes)
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr

    def training_step(self, batch, _):
        imgs, labels = batch["pixel_values"], batch["label"]
        out = self.model(imgs)
        loss = self.criterion(out, labels)
        acc = (out.argmax(1) == labels).float().mean()
        self.log_dict({"train_loss": loss, "train_acc": acc}, prog_bar=True)
        return loss

    def validation_step(self, batch, _):
        imgs, labels = batch["pixel_values"], batch["label"]
        out = self.model(imgs)
        acc = (out.argmax(1) == labels).float().mean()
        self.log("val_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return optim.Adam(self.model.classifier.parameters(), lr=self.lr)

if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml"))
    pl.seed_everything(cfg["seed"])

    _, dl_train, dl_test = get_galaxy_dataloaders(
        img_size=cfg["image_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"]
    )

    module = LinearProbeModule(hidden_size=768, num_classes=10, lr=cfg["lr_probe"])

    trainer = pl.Trainer(
        max_epochs=cfg["epochs_probe"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if cfg["fp16"] else 32,
    )
    trainer.fit(module, dl_train, dl_test)
    trainer.test(module, dl_test)
