# model.py
import torch.nn as nn
from transformers import BeitConfig, BeitForMaskedImageModeling, BeitModel

def get_pretrain_model(model_name="microsoft/beit-base-patch16-224", random_init=True):
    config = BeitConfig.from_pretrained(model_name)
    model = BeitForMaskedImageModeling(config)
    if random_init:
        model.init_weights()
    return model

def get_backbone(model_name="microsoft/beit-base-patch16-224"):
    config = BeitConfig.from_pretrained(model_name)
    return BeitModel(config)

class LinearProbe(nn.Module):
    def __init__(self, backbone, hidden_size, num_classes):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        feats = self.backbone(x, return_dict=True)
        pooled = feats.last_hidden_state[:, 0, :]  # CLS token
        return self.classifier(pooled)
