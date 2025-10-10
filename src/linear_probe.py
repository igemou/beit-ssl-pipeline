import argparse
import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch.optim as optim
from model import get_backbone, get_truncated_backbone, LinearProbe
from get_data import get_galaxy_dataloaders
from pytorch_lightning.callbacks import TQDMProgressBar
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class LinearProbeModule(pl.LightningModule):
    """
    LightningModule for training a linear probe on a frozen BEiT backbone.
    """
    def __init__(self, ckpt_path: str, lr: float, weight_decay: float, num_layers: int = None):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.weight_decay = weight_decay

        # Load full or truncated backbone
        if num_layers is not None:
            print(f"[INFO] Loading truncated backbone with {num_layers} layers.")
            backbone = get_truncated_backbone(ckpt_path, num_layers=num_layers)
        else:
            print("[INFO] Loading full backbone.")
            backbone = get_backbone(ckpt_path)

        # Initialize linear probe (frozen backbone)
        self.model = LinearProbe(backbone, hidden_size=768, num_classes=10)

        # Freeze backbone 
        for p in self.model.backbone.parameters():
            p.requires_grad = False

        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        imgs, labels = batch
        out = self.model(imgs)
        loss = self.criterion(out, labels)
        acc = (out.argmax(1) == labels).float().mean()
        self.log_dict({"train_loss": loss, "train_acc": acc}, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        imgs, labels = batch
        out = self.model(imgs)
        loss = self.criterion(out, labels)
        acc = (out.argmax(1) == labels).float().mean()
        self.log_dict({"val_loss": loss, "val_acc": acc}, prog_bar=True)

    def test_step(self, batch, batch_idx):
        imgs, labels = batch
        out = self.model(imgs)
        loss = self.criterion(out, labels)
        acc = (out.argmax(1) == labels).float().mean()
        self.log_dict({"test_loss": loss, "test_acc": acc})

    def configure_optimizers(self):
        # Only train the classifier head
        optimizer = optim.SGD(
            self.model.classifier.parameters(),
            lr=self.lr,
            momentum=0.9,
            weight_decay=self.weight_decay
        )
        return optimizer


def main(args):
    pl.seed_everything(42)

    _, dl_train, dl_val, dl_test = get_galaxy_dataloaders(
        img_size=224,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        task='probing'
    )

    model = LinearProbeModule(
        ckpt_path=args.ckpt_path,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_layers=args.num_layers
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if args.fp16 else 32,
        callbacks=[TQDMProgressBar(refresh_rate=10)]
    )

    trainer.fit(model, dl_train, dl_val)
    results = trainer.test(model, dl_test)

    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in dl_test:
            imgs = imgs.to(model.device)
            out = model(imgs)
            preds = out.argmax(dim=1).cpu()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.tolist())

    cm = confusion_matrix(y_true, y_pred, normalize='true')

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix — Linear Probe (Layer {args.num_layers})")
    plt.tight_layout()
    plt.savefig(f"confmat_layer{args.num_layers}.png", dpi=200)
    plt.show()

    print("--- Linear Probe Results ---")
    print(f"Checkpoint: {args.ckpt_path}")
    if args.num_layers:
        print(f"Depth: {args.num_layers} layers")
    print(f"Final Test Accuracy: {results[0]['test_acc']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a linear probe on a frozen BEiT backbone (optionally truncated).")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to the pretrained BEiT checkpoint.")
    parser.add_argument("--num_layers", type=int, default=None, help="Number of BEiT encoder layers to keep (for depth ablation).")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    main(args)
