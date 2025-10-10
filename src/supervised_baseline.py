import argparse
import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from get_data import get_galaxy_dataloaders
from pytorch_lightning.callbacks import TQDMProgressBar

class SupervisedBaseline(pl.LightningModule):
    """
    A fully-supervised ResNet-18 baseline trained from scratch.
    """
    def __init__(self, lr: float, weight_decay: float):
        super().__init__()
        self.save_hyperparameters()
        self.model = models.resnet18(weights=None, num_classes=10)
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.weight_decay = weight_decay

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        imgs, labels = batch
        logits = self(imgs)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(1) == labels).float().mean()
        self.log_dict({"train_loss": loss, "train_acc": acc}, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        imgs, labels = batch
        logits = self(imgs)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(1) == labels).float().mean()
        self.log_dict({"val_loss": loss, "val_acc": acc}, prog_bar=True)

    def test_step(self, batch, batch_idx):
        imgs, labels = batch
        logits = self(imgs)
        loss = self.criterion(logits, labels)
        acc = (logits.argmax(1) == labels).float().mean()
        self.log_dict({"test_loss": loss, "test_acc": acc})

    def configure_optimizers(self):
        return optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

def main(args):
    pl.seed_everything(42)

    _, dl_train, dl_val, dl_test = get_galaxy_dataloaders(
        img_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    model = SupervisedBaseline(lr=args.lr, weight_decay=args.weight_decay)

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1, 
        precision="16-mixed" if args.fp16 else 32,
        callbacks=[TQDMProgressBar(refresh_rate=10)]
    )

    trainer.fit(model, dl_train, dl_val)
    results = trainer.test(model, dl_test)
    
    print("--- Supervised Baseline Results ---")
    print(f"Final Test Accuracy: {results[0]['test_acc']:.4f}")
    print("-----------------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a supervised ResNet-18 baseline.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    main(args)