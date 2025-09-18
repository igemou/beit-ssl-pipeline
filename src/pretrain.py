import torch
import pytorch_lightning as pl
import torch.optim as optim
import yaml

from model import get_pretrain_model
from get_data import get_galaxy_dataloaders

class BEiTPretrain(pl.LightningModule):
    def __init__(self, lr, weight_decay):
        super().__init__()
        self.model = get_pretrain_model()
        self.lr = lr
        self.weight_decay = weight_decay

    def training_step(self, batch, _):
        imgs = batch["pixel_values"]
        out = self.model(imgs, return_dict=True)
        loss = out.loss
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml"))
    pl.seed_everything(cfg["seed"])

    dl_ssl, _, _ = get_galaxy_dataloaders(
        img_size=cfg["image_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"]
    )

    model = BEiTPretrain(cfg["lr_pretrain"], cfg["weight_decay"])

    trainer = pl.Trainer(
        max_epochs=cfg["epochs_pretrain"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if cfg["fp16"] else 32,
    )
    trainer.fit(model, dl_ssl)
    trainer.save_checkpoint("beit_pretrained.ckpt")
