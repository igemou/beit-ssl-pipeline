"""
BEiT backbone and linear probe classifier.
"""

import torch
import torch.nn as nn
from transformers import BeitConfig, BeitModel


def get_backbone(ckpt_path="beit_pretrained.ckpt") -> BeitModel:
    config = BeitConfig()
    model = BeitModel(config)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=False)
    for p in model.parameters():
        p.requires_grad = False
    return model


class LinearProbe(nn.Module):
    def __init__(self, backbone: BeitModel, hidden_size: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        cls_emb = out.last_hidden_state[:, 0]  # CLS token
        return self.classifier(cls_emb)
